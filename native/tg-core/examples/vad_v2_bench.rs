use std::env;
use std::f64::consts::TAU;
use std::fs;
use std::path::Path;
use std::time::Instant;
use tg_core::model::TierKind;
use tg_core::nn::hybrid::{
    detect_speech_segments_dsp, detect_speech_segments_nn, detect_speech_segments_vad_v2,
    extract_vad_posteriors_nn_with_model, extract_vad_posteriors_v2_with_model, VadParams,
    VadSegment,
};
use tg_core::nn::{MicroSegNet, VadNetV2};
use tg_core::parse_textgrid_bytes;

fn read_wav_mono(path: &Path) -> Result<(Vec<f32>, u32), String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(format!("not a valid WAV: {}", path.display()));
    }
    let mut off = 12usize;
    let mut audio_fmt = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut data_slice: Option<&[u8]> = None;

    while off + 8 <= bytes.len() {
        let id = &bytes[off..off + 4];
        let size = u32::from_le_bytes([
            bytes[off + 4],
            bytes[off + 5],
            bytes[off + 6],
            bytes[off + 7],
        ]) as usize;
        off += 8;
        if off + size > bytes.len() {
            break;
        }
        if id == b"fmt " && size >= 16 {
            audio_fmt = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
            channels = u16::from_le_bytes([bytes[off + 2], bytes[off + 3]]);
            sample_rate = u32::from_le_bytes([
                bytes[off + 4],
                bytes[off + 5],
                bytes[off + 6],
                bytes[off + 7],
            ]);
            bits_per_sample = u16::from_le_bytes([bytes[off + 14], bytes[off + 15]]);
        } else if id == b"data" {
            data_slice = Some(&bytes[off..off + size]);
        }
        off += size + (size & 1);
    }

    let data = data_slice.ok_or_else(|| "missing data chunk".to_string())?;
    let ch = channels.max(1) as usize;
    let samples = match (audio_fmt, bits_per_sample) {
        (1, 16) => {
            let n = data.len() / (2 * ch);
            let mut out = Vec::with_capacity(n);
            for f in 0..n {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    let p = (f * ch + c) * 2;
                    acc += (i16::from_le_bytes([data[p], data[p + 1]]) as f32) / 32768.0;
                }
                out.push(acc / (ch as f32));
            }
            out
        }
        (3, 32) => {
            let n = data.len() / (4 * ch);
            let mut out = Vec::with_capacity(n);
            for f in 0..n {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    let p = (f * ch + c) * 4;
                    acc += f32::from_le_bytes([data[p], data[p + 1], data[p + 2], data[p + 3]]);
                }
                out.push(acc / (ch as f32));
            }
            out
        }
        _ => return Err(format!("unsupported WAV fmt={audio_fmt} bits={bits_per_sample}")),
    };
    Ok((samples, sample_rate))
}

struct Rng64(u64);
impl Rng64 {
    fn next_f64(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
    fn next_signed(&mut self) -> f64 {
        2.0 * self.next_f64() - 1.0
    }
    fn next_gauss(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
    }
}

fn eval_frame_metrics(
    dur_sec: f64,
    gt_segs: &[(f64, f64)],
    pred_segs: &[VadSegment],
) -> (f64, f64, f64, usize) {
    let n = ((dur_sec * 100.0).ceil() as usize).max(1);
    let mut gt = vec![false; n];
    let mut pr = vec![false; n];
    for &(s, e) in gt_segs {
        let lo = (s * 100.0).floor().max(0.0) as usize;
        let hi = ((e * 100.0).ceil() as usize).min(n);
        for slot in &mut gt[lo.min(n)..hi] {
            *slot = true;
        }
    }
    for seg in pred_segs {
        let lo = (seg.start * 100.0).floor().max(0.0) as usize;
        let hi = ((seg.end * 100.0).ceil() as usize).min(n);
        for slot in &mut pr[lo.min(n)..hi] {
            *slot = true;
        }
    }
    let (mut tp, mut fp, mut fn_) = (0usize, 0usize, 0usize);
    for i in 0..n {
        match (gt[i], pr[i]) {
            (true, true) => tp += 1,
            (false, true) => fp += 1,
            (true, false) => fn_ += 1,
            (false, false) => {}
        }
    }
    let prec = if tp + fp > 0 { tp as f64 / (tp + fp) as f64 } else { 0.0 };
    let rec = if tp + fn_ > 0 { tp as f64 / (tp + fn_) as f64 } else { 0.0 };
    let f1 = if prec + rec > 0.0 { 2.0 * prec * rec / (prec + rec) } else { 0.0 };

    // Count mid-speech holes: false runs inside GT speech intervals (>= 20ms, surrounded by true inside GT)
    let mut holes = 0usize;
    for &(s, e) in gt_segs {
        let lo = (s * 100.0).floor().max(0.0) as usize;
        let hi = ((e * 100.0).ceil() as usize).min(n);
        let mut seen_true = false;
        let mut i = lo;
        while i < hi {
            if pr[i] {
                seen_true = true;
                i += 1;
            } else {
                let h0 = i;
                while i < hi && !pr[i] {
                    i += 1;
                }
                if seen_true && i < hi && (i - h0) >= 2 {
                    holes += 1;
                }
            }
        }
    }

    (f1 * 100.0, prec * 100.0, rec * 100.0, holes)
}

fn fp_rate_pct(dur_sec: f64, segs: &[VadSegment]) -> f64 {
    if dur_sec <= 0.0 {
        return 0.0;
    }
    let total_speech: f64 = segs.iter().map(|s| (s.end - s.start).max(0.0)).sum();
    (total_speech / dur_sec * 100.0).min(100.0)
}

fn load_gt_segments(tg_path: &Path, tier_names: &[&str]) -> Vec<(f64, f64)> {
    let bytes = fs::read(tg_path).expect("read TextGrid");
    let tg = parse_textgrid_bytes(&bytes).expect("parse TextGrid");
    let mut raw = Vec::new();
    for &tname in tier_names {
        if let Some(tier) = tg.tiers.iter().find(|t| t.kind == TierKind::IntervalTier && t.name == tname) {
            for iv in &tier.intervals {
                if !iv.text.trim().is_empty() && iv.xmax > iv.xmin {
                    raw.push((iv.xmin, iv.xmax));
                }
            }
        }
    }
    raw.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut merged: Vec<(f64, f64)> = Vec::new();
    for (s, e) in raw {
        if let Some(last) = merged.last_mut() {
            if s - last.1 < 0.180 {
                last.1 = last.1.max(e);
                continue;
            }
        }
        merged.push((s, e));
    }
    merged
}

fn rms_db_active(samples: &[f32], sr: u32, segs: &[(f64, f64)]) -> f64 {
    let mut sum_sq = 0.0f64;
    let mut cnt = 0usize;
    for &(s, e) in segs {
        let lo = (s * sr as f64).floor().max(0.0) as usize;
        let hi = ((e * sr as f64).ceil() as usize).min(samples.len());
        for &v in &samples[lo.min(samples.len())..hi] {
            sum_sq += (v as f64) * (v as f64);
            cnt += 1;
        }
    }
    10.0 * (sum_sq / (cnt.max(1) as f64) + 1e-12).log10()
}

fn gen_pink_noise(n: usize, seed: u64) -> Vec<f64> {
    let mut rng = Rng64(seed);
    let mut b = [0.0f64; 7];
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let w = rng.next_gauss();
        b[0] = 0.99886 * b[0] + w * 0.0555179;
        b[1] = 0.99332 * b[1] + w * 0.0750759;
        b[2] = 0.96900 * b[2] + w * 0.1538520;
        b[3] = 0.86650 * b[3] + w * 0.3104856;
        b[4] = 0.55000 * b[4] + w * 0.5329522;
        b[5] = -0.7616 * b[5] - w * 0.0168980;
        let p = b[0] + b[1] + b[2] + b[3] + b[4] + b[5] + b[6] + w * 0.5362;
        b[6] = w * 0.115926;
        out.push(p);
    }
    let rms = (out.iter().map(|v| v * v).sum::<f64>() / (n.max(1) as f64)).sqrt().max(1e-9);
    for v in &mut out {
        *v /= rms;
    }
    out
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("Usage: vad_v2_bench <repo_root> <tgrid-vad-1.0.tgnn>");
        std::process::exit(1);
    }
    let root = Path::new(&args[1]);
    let vad2_path = Path::new(&args[2]);
    let vad2_bytes = fs::read(vad2_path).expect("read vad2 .tgnn");
    let vad2 = VadNetV2::from_bytes(&vad2_bytes).expect("parse vad2 .tgnn");
    let v1_bytes = fs::read(root.join("tools/microseg-train/artifacts/tgrid-acouseg-1.0.tgnn"))
        .or_else(|_| fs::read(root.join("tools/microseg-train/artifacts/tgrid_microseg_v3_h96.tgnn")))
        .expect("read AcouSeg 1.0 backup .tgnn for comparison");
    let v1_net = MicroSegNet::from_bytes(&v1_bytes).expect("parse AcouSeg 1.0 .tgnn");
    let v1 = &v1_net;
    let params = VadParams::default();

    println!(
        "=== TRACK A GOLDEN VAD BENCHMARK (TGrid-VAD 1.0: tag={} size={} B / {:.2} KiB) ===",
        vad2.header.model_tag,
        vad2_bytes.len(),
        vad2_bytes.len() as f64 / 1024.0
    );

    // 1. Real Samples Evaluation (Acoustic Word-Level GT merged at merge_gap_ms=180ms = true speech intervals!)
    let real_cases: Vec<(&str, &str, &[&str])> = vec![
        ("samples/tts_stress_tests/01_code_switch_fast_pause.wav", "samples/tts_stress_tests/01_code_switch_fast_pause.TextGrid", &["word"]),
        ("samples/tts_stress_tests/02_fricatives_whisper_short.wav", "samples/tts_stress_tests/02_fricatives_whisper_short.TextGrid", &["word"]),
        ("samples/tts_stress_tests/03_prosody_intonation_dialog.wav", "samples/tts_stress_tests/03_prosody_intonation_dialog.TextGrid", &["word"]),
        ("samples/tts_stress_tests/04_fieldwork_carrier_ipa.wav", "samples/tts_stress_tests/04_fieldwork_carrier_ipa.TextGrid", &["word"]),
        ("samples/tts_split_eval/01_long_monologue_zh.wav", "samples/tts_split_eval/01_long_monologue_zh.TextGrid", &["汉字"]),
        ("samples/tts_split_eval/02_long_dialogue_2spk.wav", "samples/tts_split_eval/02_long_dialogue_2spk.TextGrid", &["说话人A", "说话人B"]),
        ("samples/tts_split_eval/03_wordlist_continuous_long.wav", "samples/tts_split_eval/03_wordlist_continuous_long.TextGrid", &["单字"]),
        ("samples/tts_split_eval/05_short_words_en.wav", "samples/tts_split_eval/05_short_words_en.TextGrid", &["word"]),
    ];

    println!("\n--- [1] Real Samples (DSP vs AcouSeg 1.0 vs TGrid-VAD 1.0) ---");
    println!("{:<36} | {:^17} | {:^22} | {:^22}", "Sample", "DSP F1/Rec/Holes", "AcouSeg1 F1/Rec/Holes", "VAD1.0 F1/Rec/Holes");
    println!("{}", "-".repeat(106));

    let mut clean_f1_sum = 0.0f64;
    let mut clean_rec_sum = 0.0f64;
    let mut clean_cnt = 0usize;
    let mut v1_holes_total = 0usize;
    let mut v2_holes_total = 0usize;

    for (wav_rel, tg_rel, tiers) in &real_cases {
        let Ok((samples, sr)) = read_wav_mono(&root.join(wav_rel)) else { continue; };
        let gt = load_gt_segments(&root.join(tg_rel), tiers);
        let dur = samples.len() as f64 / sr as f64;

        let s_dsp = detect_speech_segments_dsp(&samples, sr, &params);
        let s_v1 = detect_speech_segments_nn(&samples, sr, &params, v1);
        let s_v2 = detect_speech_segments_vad_v2(&samples, sr, &params, &vad2);

        let (df1, _dp, drec, dh) = eval_frame_metrics(dur, &gt, &s_dsp);
        let (v1f1, _v1p, v1rec, v1h) = eval_frame_metrics(dur, &gt, &s_v1);
        let (v2f1, _v2p, v2rec, v2h) = eval_frame_metrics(dur, &gt, &s_v2);

        let name = Path::new(wav_rel).file_name().unwrap().to_string_lossy();
        println!(
            "{:<36} | {:5.2}%/{:5.2}%/{:2} | {:6.2}%/{:6.2}%/{:3}    | {:6.2}%/{:6.2}%/{:3}",
            name, df1, drec, dh, v1f1, v1rec, v1h, v2f1, v2rec, v2h
        );
        clean_f1_sum += v2f1;
        clean_rec_sum += v2rec;
        clean_cnt += 1;
        v1_holes_total += v1h;
        v2_holes_total += v2h;
    }
    println!(
        "Mean VAD 1.0 F1={:.2}% Rec={:.2}% | Total Mid-Speech Holes: AcouSeg1={} -> VAD1.0={}",
        clean_f1_sum / clean_cnt.max(1) as f64,
        clean_rec_sum / clean_cnt.max(1) as f64,
        v1_holes_total,
        v2_holes_total
    );

    // Also inspect raw p_vad mean & low-dip rate on real samples
    println!("\n--- [1b] Mid-Speech Raw Probability Stability (p_vad on GT speech frames) ---");
    for (wav_rel, tg_rel, tiers) in &real_cases[..6] {
        let Ok((samples, sr)) = read_wav_mono(&root.join(wav_rel)) else { continue; };
        let gt = load_gt_segments(&root.join(tg_rel), tiers);
        let t_v1 = extract_vad_posteriors_nn_with_model(&samples, sr, 0.0, v1);
        let t_v2 = extract_vad_posteriors_v2_with_model(&samples, sr, 0.0, None, &vad2);
        let mut s1 = 0.0f64;
        let mut s2 = 0.0f64;
        let mut dip1 = 0usize;
        let mut dip2 = 0usize;
        let mut cnt = 0usize;
        for &(a, b) in &gt {
            // Trim 80ms edges to measure core interior speech
            if b - a < 0.25 { continue; }
            let lo = ((a + 0.08) * 100.0).ceil() as usize;
            let hi = ((b - 0.08) * 100.0).floor() as usize;
            for f in lo..hi.min(t_v1.num_frames).min(t_v2.num_frames) {
                let p1 = t_v1.p_vad[f] as f64 / 255.0;
                let p2 = t_v2.p_vad[f] as f64 / 255.0;
                s1 += p1;
                s2 += p2;
                if p1 < 0.44 { dip1 += 1; }
                if p2 < 0.44 { dip2 += 1; }
                cnt += 1;
            }
        }
        let name = Path::new(wav_rel).file_name().unwrap().to_string_lossy();
        println!(
            "{:<36} | AcouSeg1 mean={:.3} (<0.44: {:5.1}%) | VAD1.0 mean={:.3} (<0.44: {:5.1}%)",
            name,
            s1 / cnt.max(1) as f64,
            dip1 as f64 / cnt.max(1) as f64 * 100.0,
            s2 / cnt.max(1) as f64,
            dip2 as f64 / cnt.max(1) as f64 * 100.0
        );
    }

    // 2. Dynamic Range Stress Test: Loud (-6 dBFS) beside Weak (-40 dBFS) on -62 dBFS floor (SNR +22 dB)
    println!("\n--- [2] Strong-Voice Blinding Stress Test (-6 dBFS beside -40 dBFS, Floor -62 dBFS, Weak SNR +22 dB) ---");
    if let Ok((raw_mono, sr_m)) = read_wav_mono(&root.join("samples/tts_split_eval/01_long_monologue_zh.wav")) {
        let gt_m = load_gt_segments(&root.join("samples/tts_split_eval/01_long_monologue_zh.TextGrid"), &["句子"]);
        // Pick two clean ~2.2s speech segments from real speech
        let seg_loud_src = gt_m.iter().find(|&&(a, b)| b - a >= 2.0).copied().unwrap_or((1.0, 3.2));
        let seg_weak_src = gt_m.iter().rev().find(|&&(a, b)| b - a >= 2.0).copied().unwrap_or((5.0, 7.2));

        let extract_norm = |s: f64, e: f64, target_db: f64| -> Vec<f32> {
            let lo = (s * sr_m as f64).floor() as usize;
            let hi = ((e * sr_m as f64).ceil() as usize).min(raw_mono.len());
            let mut slice = raw_mono[lo..hi].to_vec();
            let cur_rms = (slice.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / slice.len().max(1) as f64).sqrt().max(1e-9);
            let target_rms = 10.0_f64.powf(target_db / 20.0);
            let gain = (target_rms / cur_rms) as f32;
            for v in &mut slice {
                *v = (*v * gain).clamp(-0.98, 0.98);
            }
            slice
        };

        let loud_clip = extract_norm(seg_loud_src.0, (seg_loud_src.0 + 2.2).min(seg_loud_src.1), -6.0);
        let weak_clip = extract_norm(seg_weak_src.0, (seg_weak_src.0 + 2.2).min(seg_weak_src.1), -40.0);

        let total_s = 16usize;
        let n_tot = total_s * sr_m as usize;
        let floor_amp = 10.0_f64.powf(-62.0 / 20.0);
        let pink = gen_pink_noise(n_tot, 0x1122_3344);
        let mut mix: Vec<f32> = pink.iter().map(|&v| (v * floor_amp) as f32).collect();

        // Place loud at [2.0..4.2], adjacent weak at [4.8..7.0] (0.6s after loud!), far weak at [11.5..13.7]
        let place = |buf: &mut [f32], clip: &[f32], t0: f64| -> (f64, f64) {
            let off = (t0 * sr_m as f64).round() as usize;
            let len = clip.len().min(buf.len().saturating_sub(off));
            for i in 0..len {
                buf[off + i] = (buf[off + i] + clip[i]).clamp(-0.99, 0.99);
            }
            (t0, t0 + len as f64 / sr_m as f64)
        };
        let _r_loud = place(&mut mix, &loud_clip, 2.0);
        let r_weak_adj = place(&mut mix, &weak_clip, 4.8);
        let r_weak_far = place(&mut mix, &weak_clip, 11.5);

        let weak_recall = |segs: &[VadSegment], r: (f64, f64)| -> f64 {
            let mut hit = 0.0f64;
            for s in segs {
                let ov = s.end.min(r.1) - s.start.max(r.0);
                if ov > 0.0 {
                    hit += ov;
                }
            }
            hit / (r.1 - r.0).max(1e-6) * 100.0
        };

        let d_s = detect_speech_segments_dsp(&mix, sr_m, &params);
        let v1_s = detect_speech_segments_nn(&mix, sr_m, &params, v1);
        let v2_s = detect_speech_segments_vad_v2(&mix, sr_m, &params, &vad2);

        println!(
            "Adjacent Weak (-40dB, 0.6s after -6dB) Recall | DSP={:6.2}% | AcouSeg1={:6.2}% | VAD1.0={:6.2}%",
            weak_recall(&d_s, r_weak_adj),
            weak_recall(&v1_s, r_weak_adj),
            weak_recall(&v2_s, r_weak_adj)
        );
        println!(
            "Far Weak (-40dB, 7.3s after -6dB)      Recall | DSP={:6.2}% | AcouSeg1={:6.2}% | VAD1.0={:6.2}%",
            weak_recall(&d_s, r_weak_far),
            weak_recall(&v1_s, r_weak_far),
            weak_recall(&v2_s, r_weak_far)
        );
    }

    // 3. Harsh Low-SNR Fieldwork (+5 dB & 0 dB)
    println!("\n--- [3] Harsh Low-SNR Fieldwork (+5 dB & 0 dB pink+hum noise on 01_code_switch & 04_fieldwork) ---");
    for snr_db in [5.0f64, 0.0f64] {
        let mut d_rec_s = 0.0; let mut d_fp_s = 0.0;
        let mut v1_rec_s = 0.0; let mut v1_fp_s = 0.0;
        let mut v2_rec_s = 0.0; let mut v2_fp_s = 0.0;
        let mut n_f = 0usize;
        for (wav_rel, tg_rel) in [
            ("samples/tts_stress_tests/01_code_switch_fast_pause.wav", "samples/tts_stress_tests/01_code_switch_fast_pause.TextGrid"),
            ("samples/tts_stress_tests/04_fieldwork_carrier_ipa.wav", "samples/tts_stress_tests/04_fieldwork_carrier_ipa.TextGrid"),
        ] {
            let Ok((clean, sr)) = read_wav_mono(&root.join(wav_rel)) else { continue; };
            let gt = load_gt_segments(&root.join(tg_rel), &["utterance"]);
            let speech_db = rms_db_active(&clean, sr, &gt);
            let noise_rms = 10.0_f64.powf((speech_db - snr_db) / 20.0);
            let pink = gen_pink_noise(clean.len(), (snr_db as u64).wrapping_add(0xABC0));
            let noisy: Vec<f32> = clean
                .iter()
                .enumerate()
                .map(|(i, &s)| {
                    let t = i as f64 / sr as f64;
                    let hum = 0.15 * (TAU * 50.0 * t).sin();
                    (s as f64 + (pink[i] + hum) * noise_rms).clamp(-0.99, 0.99) as f32
                })
                .collect();
            let dur = noisy.len() as f64 / sr as f64;

            let calc_rec_fp = |segs: &[VadSegment]| -> (f64, f64) {
                let n = ((dur * 100.0).ceil() as usize).max(1);
                let mut g = vec![false; n];
                let mut p = vec![false; n];
                for &(a, b) in &gt {
                    for s in &mut g[(a * 100.0).floor() as usize..((b * 100.0).ceil() as usize).min(n)] { *s = true; }
                }
                for seg in segs {
                    for s in &mut p[(seg.start * 100.0).floor() as usize..((seg.end * 100.0).ceil() as usize).min(n)] { *s = true; }
                }
                let (mut tp, mut fp, mut tn, mut fn_) = (0usize, 0usize, 0usize, 0usize);
                for i in 0..n {
                    match (g[i], p[i]) {
                        (true, true) => tp += 1,
                        (false, true) => fp += 1,
                        (false, false) => tn += 1,
                        (true, false) => fn_ += 1,
                    }
                }
                let rec = tp as f64 / (tp + fn_).max(1) as f64 * 100.0;
                let fpr = fp as f64 / (fp + tn).max(1) as f64 * 100.0;
                (rec, fpr)
            };

            let (dr, df) = calc_rec_fp(&detect_speech_segments_dsp(&noisy, sr, &params));
            let (r1, f1) = calc_rec_fp(&detect_speech_segments_nn(&noisy, sr, &params, v1));
            let (r2, f2) = calc_rec_fp(&detect_speech_segments_vad_v2(&noisy, sr, &params, &vad2));
            d_rec_s += dr; d_fp_s += df;
            v1_rec_s += r1; v1_fp_s += f1;
            v2_rec_s += r2; v2_fp_s += f2;
            n_f += 1;
        }
        println!(
            "SNR {:+4.1} dB | DSP Rec={:5.2}% FP={:5.2}% | AcouSeg1 Rec={:5.2}% FP={:5.2}% | VAD1.0 Rec={:5.2}% FP={:5.2}%",
            snr_db,
            d_rec_s / n_f as f64, d_fp_s / n_f as f64,
            v1_rec_s / n_f as f64, v1_fp_s / n_f as f64,
            v2_rec_s / n_f as f64, v2_fp_s / n_f as f64
        );
    }

    // 4. Pure Non-Speech Zero-FP Stress Suite (12 s each @ 16 kHz)
    println!("\n--- [4] Pure Non-Speech Zero-FP Stress Suite (12 s each, target FP <= 1.0%) ---");
    let sr_neg = 16_000u32;
    let n_neg = 12 * sr_neg as usize;
    let dur_neg = 12.0f64;

    let neg_silence = vec![0.0f32; n_neg];

    let pink_neg = gen_pink_noise(n_neg, 0xCAFE_0001);
    let neg_ac_hum: Vec<f32> = (0..n_neg)
        .map(|i| {
            let t = i as f64 / sr_neg as f64;
            let hum = 0.04 * (TAU * 50.0 * t).sin() + 0.02 * (TAU * 100.0 * t).sin() + 0.01 * (TAU * 150.0 * t).sin();
            (hum + pink_neg[i] * 0.03) as f32
        })
        .collect();

    // Keyboard typing clicks (sharp damped transients every ~110-190ms)
    let mut rng_kb = Rng64(0xCAFE_0002);
    let mut neg_keyboard: Vec<f32> = pink_neg.iter().map(|&v| (v * 0.002) as f32).collect();
    let mut pos = 4000usize;
    while pos + 800 < n_neg {
        let amp = 0.15 + 0.25 * rng_kb.next_f64();
        let f_click = 1800.0 + 2500.0 * rng_kb.next_f64();
        for k in 0..480 {
            let env = (-(k as f64) / 45.0).exp();
            let s = env * amp * (0.6 * rng_kb.next_signed() + 0.4 * (TAU * f_click * k as f64 / 16000.0).sin());
            neg_keyboard[pos + k] = (neg_keyboard[pos + k] + s as f32).clamp(-0.98, 0.98);
        }
        pos += 1400 + (rng_kb.next_f64() * 2400.0) as usize;
    }

    // Paper rustle & breath puffs (high-pass noise swells)
    let mut rng_pr = Rng64(0xCAFE_0003);
    let mut neg_paper = vec![0.0f32; n_neg];
    let mut prev_w = 0.0f64;
    for i in 0..n_neg {
        let t = i as f64 / 16000.0;
        let w = rng_pr.next_gauss();
        let hp = w - 0.90 * prev_w;
        prev_w = w;
        let cyc = t % 2.4;
        let env = if (0.3..1.0).contains(&cyc) {
            ((cyc - 0.3) * std::f64::consts::PI / 0.7).sin().powi(2) * 0.06
        } else {
            0.001
        };
        neg_paper[i] = (hp * env) as f32;
    }

    // Pure Instrumental Music (chord progression C-Am-F-G with soft rhythm, no vocals)
    let chords: [[f64; 4]; 4] = [
        [130.81, 261.63, 329.63, 392.00],
        [110.00, 220.00, 261.63, 329.63],
        [174.61, 220.00, 261.63, 349.23],
        [196.00, 246.94, 293.66, 392.00],
    ];
    let mut neg_music = vec![0.0f32; n_neg];
    for i in 0..n_neg {
        let t = i as f64 / 16000.0;
        let bar = ((t / 1.5).floor() as usize) % 4;
        let beat = t % 0.5;
        let pluck = (-beat * 4.5).exp();
        let mut v = 0.0f64;
        for &f in &chords[bar] {
            v += 0.14 * (TAU * f * t).sin()
                + 0.07 * (TAU * 2.0 * f * t).sin()
                + 0.03 * (TAU * 3.0 * f * t).sin();
        }
        let kick = 0.18 * (-beat * 28.0).exp() * (TAU * (55.0 + 70.0 * (-beat * 25.0).exp()) * beat).sin();
        neg_music[i] = (v * (0.45 + 0.55 * pluck) + kick).clamp(-0.95, 0.95) as f32;
    }

    for (name, pcm) in [
        ("Digital Silence", &neg_silence),
        ("Steady AC Hum + Pink Noise", &neg_ac_hum),
        ("Keyboard Typing Clicks", &neg_keyboard),
        ("Paper Rustle / Breath", &neg_paper),
        ("Pure Instrumental Music", &neg_music),
    ] {
        let fp_d = fp_rate_pct(dur_neg, &detect_speech_segments_dsp(pcm, sr_neg, &params));
        let fp_1 = fp_rate_pct(dur_neg, &detect_speech_segments_nn(pcm, sr_neg, &params, v1));
        let fp_2 = fp_rate_pct(dur_neg, &detect_speech_segments_vad_v2(pcm, sr_neg, &params, &vad2));
        println!(
            "{:<30} | DSP FP={:5.2}% | AcouSeg1 FP={:5.2}% | VAD1.0 FP={:5.2}%",
            name, fp_d, fp_1, fp_2
        );
    }

    // 5. Latency Benchmark (60 s audio, Native Rust Release)
    println!("\n--- [5] 60 s Audio VAD Latency (Native Rust) ---");
    let pcm_60s: Vec<f32> = gen_pink_noise(16_000 * 60, 0x9999).into_iter().map(|v| (v * 0.05) as f32).collect();
    let _ = detect_speech_segments_vad_v2(&pcm_60s[..16_000], 16_000, &params, &vad2);
    let t0 = Instant::now();
    let _ = detect_speech_segments_nn(&pcm_60s, 16_000, &params, v1);
    let ms_v1 = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    let _ = detect_speech_segments_vad_v2(&pcm_60s, 16_000, &params, &vad2);
    let ms_v2 = t1.elapsed().as_secs_f64() * 1000.0;
    println!(
        "60 s VAD Latency | AcouSeg 1.0 = {:.1} ms | TGrid-VAD 1.0 = {:.1} ms (Speedup = {:.2}x)",
        ms_v1,
        ms_v2,
        ms_v1 / ms_v2.max(0.1)
    );
}
