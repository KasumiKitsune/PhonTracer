use serde::Deserialize;
use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::Path;
use std::time::Instant;
use tg_core::acoustic_split::{
    align_split_boundaries, AcousticClass, AcousticSplitInput, AcousticSplitOutput,
    SplitGranularity,
};
use tg_core::model::TierKind;
use tg_core::nn::{
    align_split_boundaries_hybrid, align_split_boundaries_seg_v2, MicroSegNet, SegNetV2,
};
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
            let n_frames = data.len() / (2 * ch);
            let mut out = Vec::with_capacity(n_frames);
            for f in 0..n_frames {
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
            let n_frames = data.len() / (4 * ch);
            let mut out = Vec::with_capacity(n_frames);
            for f in 0..n_frames {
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

fn infer_acoustic_class(label: &str, granularity: SplitGranularity) -> (AcousticClass, f64) {
    if matches!(granularity, SplitGranularity::Syllable | SplitGranularity::Word) {
        return (AcousticClass::Syllable, 1.0);
    }
    let s = label.trim();
    if s.is_empty() {
        return (AcousticClass::Other, 1.0);
    }
    let low = s.to_lowercase();
    let first = low.chars().next().unwrap_or(' ');
    if matches!(
        first,
        'p' | 't' | 'k' | 'q' | 'ʔ' | 'f' | 's' | 'ʃ' | 'ʂ' | 'ɕ' | 'x' | 'χ' | 'h' | 'θ' | 'ç' | 'ɬ' | 'c'
    ) {
        return (AcousticClass::VoicelessObs, 0.85);
    }
    if matches!(
        first,
        'b' | 'd' | 'g' | 'ɡ' | 'v' | 'z' | 'ʒ' | 'ʐ' | 'ʑ' | 'ð' | 'ɣ' | 'ʁ' | 'ɦ' | 'ɖ' | 'ɟ'
    ) {
        return (AcousticClass::VoicedObs, 0.85);
    }
    if matches!(
        first,
        'm' | 'n' | 'ŋ' | 'ɲ' | 'ɳ' | 'l' | 'ɭ' | 'r' | 'ɹ' | 'ɻ' | 'ɾ' | 'j' | 'w' | 'ɥ' | 'ʋ' | 'y'
    ) {
        return (AcousticClass::NasalLiquid, 0.90);
    }
    (AcousticClass::Vowel, 1.25)
}

#[derive(Default)]
struct SplitMetrics {
    name: String,
    n_cases: usize,
    n_cuts: usize,
    fallbacks: usize,
    errors_ms: Vec<f64>,
    total_time_ms: f64,
}

impl SplitMetrics {
    fn record(&mut self, out: &AcousticSplitOutput, gt_cuts: &[f64], ms: f64) {
        self.n_cases += 1;
        self.total_time_ms += ms;
        if out.fallback_to_equal {
            self.fallbacks += 1;
        }
        for (&pred, &gt) in out.cuts.iter().zip(gt_cuts.iter()) {
            self.n_cuts += 1;
            self.errors_ms.push((pred - gt).abs() * 1000.0);
        }
    }

    fn summary_json(&self) -> String {
        let n = self.errors_ms.len();
        if n == 0 {
            return format!("{{\"name\":\"{}\",\"cases\":{},\"cuts\":0}}", self.name, self.n_cases);
        }
        let mae = self.errors_ms.iter().sum::<f64>() / (n as f64);
        let mut sorted = self.errors_ms.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let p50 = sorted[n / 2];
        let p90 = sorted[((n - 1) as f64 * 0.90).round() as usize];
        let hit10 = 100.0 * (self.errors_ms.iter().filter(|&&e| e <= 10.0).count() as f64) / (n as f64);
        let hit20 = 100.0 * (self.errors_ms.iter().filter(|&&e| e <= 20.0).count() as f64) / (n as f64);
        let cat50 = 100.0 * (self.errors_ms.iter().filter(|&&e| e > 50.0).count() as f64) / (n as f64);
        let fb_rate = 100.0 * (self.fallbacks as f64) / (self.n_cases.max(1) as f64);
        let avg_ms = self.total_time_ms / (self.n_cases.max(1) as f64);
        format!(
            "{{\"name\":\"{}\",\"cases\":{},\"cuts\":{},\"mae_ms\":{:.2},\"p50_ms\":{:.2},\"p90_ms\":{:.2},\"hit10_pct\":{:.2},\"hit20_pct\":{:.2},\"err_gt50_pct\":{:.2},\"fallback_pct\":{:.2},\"avg_latency_ms\":{:.3}}}",
            self.name, self.n_cases, n, mae, p50, p90, hit10, hit20, cat50, fb_rate, avg_ms
        )
    }
}

#[derive(Deserialize)]
struct ManifestTask {
    group: String,
    wav: String,
    granularity: String,
    xmin: f64,
    xmax: f64,
    gt_cuts: Vec<f64>,
    labels: Vec<String>,
}

fn eval_blind_manifest(manifest_path: &Path, m1: &MicroSegNet, m2: &SegNetV2) {
    let base_dir = manifest_path.parent().unwrap_or_else(|| Path::new("."));
    let text = fs::read_to_string(manifest_path).expect("read blind_manifest.jsonl");
    let mut wav_cache: HashMap<String, (Vec<f32>, u32)> = HashMap::new();
    let mut buckets: HashMap<String, SplitMetrics> = HashMap::new();

    let mut rec = |key: &str, out: &AcousticSplitOutput, gt: &[f64], ms: f64| {
        buckets
            .entry(key.to_string())
            .or_insert_with(|| SplitMetrics {
                name: key.to_string(),
                ..Default::default()
            })
            .record(out, gt, ms);
    };

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(task) = serde_json::from_str::<ManifestTask>(trimmed) else {
            continue;
        };
        if task.labels.len() < 2 || task.gt_cuts.len() + 1 != task.labels.len() {
            continue;
        }
        let wav_path = if Path::new(&task.wav).is_absolute() {
            Path::new(&task.wav).to_path_buf()
        } else {
            base_dir.join(&task.wav)
        };
        let key_w = wav_path.to_string_lossy().into_owned();
        if !wav_cache.contains_key(&key_w) {
            if let Ok(decoded) = read_wav_mono(&wav_path) {
                wav_cache.insert(key_w.clone(), decoded);
            } else {
                continue;
            }
        }
        let (samples, sr) = &wav_cache[&key_w];
        let gran = match task.granularity.as_str() {
            "phone" => SplitGranularity::Phone,
            "onset_rime" => SplitGranularity::OnsetRime,
            "word" => SplitGranularity::Word,
            _ => SplitGranularity::Syllable,
        };
        let sub_tag = if matches!(gran, SplitGranularity::Phone | SplitGranularity::OnsetRime) {
            "phone"
        } else {
            "syl"
        };

        let mut weights = Vec::with_capacity(task.labels.len());
        let mut classes = Vec::with_capacity(task.labels.len());
        for lbl in &task.labels {
            let (cls, w) = infer_acoustic_class(lbl, gran);
            classes.push(cls);
            weights.push(w);
        }

        let k_segs = task.labels.len();
        let eq_cuts: Vec<f64> = (1..k_segs)
            .map(|i| task.xmin + (i as f64 / k_segs as f64) * (task.xmax - task.xmin))
            .collect();
        let eq_out = AcousticSplitOutput {
            cuts: eq_cuts,
            confidence: 0.0,
            fallback_to_equal: false,
            speech_span: (task.xmin, task.xmax),
            cut_confidences: Vec::new(),
            candidate_peaks: Vec::new(),
        };

        let inp = AcousticSplitInput {
            samples,
            sample_rate: *sr,
            samples_origin_sec: 0.0,
            xmin: task.xmin,
            xmax: task.xmax,
            granularity: gran,
            duration_weights: &weights,
            acoustic_classes: &classes,
            f0_frames: None,
            pause_after_indices: &[],
            pinned_cuts: &[],
        };

        let t0 = Instant::now();
        let r_out = align_split_boundaries(&inp);
        let r_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let o1 = align_split_boundaries_hybrid(&inp, m1);
        let ms1 = t1.elapsed().as_secs_f64() * 1000.0;

        let t2 = Instant::now();
        let o2 = align_split_boundaries_seg_v2(&inp, m2);
        let ms2 = t2.elapsed().as_secs_f64() * 1000.0;

        for (method, out, ms) in [
            ("equal", &eq_out, 0.0),
            ("dsp", &r_out, r_ms),
            ("acouseg1", &o1, ms1),
            ("seg2", &o2, ms2),
        ] {
            rec(&format!("{method}__{}__{sub_tag}", task.group), out, &task.gt_cuts, ms);
            rec(&format!("{method}__ALL_BLIND__{sub_tag}"), out, &task.gt_cuts, ms);
        }
    }

    let mut keys: Vec<String> = buckets.keys().cloned().collect();
    keys.sort();
    println!("=== TRACK B PUBLIC GOLD BLIND BENCHMARK (Equal vs DSP vs AcouSeg 1.0 vs TGrid-Seg 2.0) ===");
    for k in keys {
        println!("{}", buckets[&k].summary_json());
    }
}

fn eval_local_samples_smoke_and_latency(repo_root: &Path, m1: &MicroSegNet, m2: &SegNetV2) {
    let pairs = [
        ("samples/tts_stress_tests/01_code_switch_fast_pause.wav", "samples/tts_stress_tests/01_code_switch_fast_pause.TextGrid", "word", "syllable_ipa", SplitGranularity::Syllable),
        ("samples/tts_stress_tests/02_fricatives_whisper_short.wav", "samples/tts_stress_tests/02_fricatives_whisper_short.TextGrid", "word", "phone_ipa", SplitGranularity::Phone),
        ("samples/tts_stress_tests/04_fieldwork_carrier_ipa.wav", "samples/tts_stress_tests/04_fieldwork_carrier_ipa.TextGrid", "word", "phone_ipa", SplitGranularity::Phone),
    ];

    let mut m_eq = SplitMetrics { name: "local_smoke_equal".into(), ..Default::default() };
    let mut m_dsp = SplitMetrics { name: "local_smoke_dsp".into(), ..Default::default() };
    let mut m_v1 = SplitMetrics { name: "local_smoke_acouseg1".into(), ..Default::default() };
    let mut m_v2 = SplitMetrics { name: "local_smoke_seg2".into(), ..Default::default() };

    for (wav_rel, tg_rel, p_name, c_name, gran) in pairs {
        let Ok((samples, sr)) = read_wav_mono(&repo_root.join(wav_rel)) else { continue; };
        let Ok(tg_bytes) = fs::read(repo_root.join(tg_rel)) else { continue; };
        let Ok(tg) = parse_textgrid_bytes(&tg_bytes) else { continue; };
        let find_t = |n: &str| tg.tiers.iter().find(|t| t.kind == TierKind::IntervalTier && t.name == n);
        let (Some(pt), Some(ct)) = (find_t(p_name), find_t(c_name)) else { continue; };

        for p_iv in &pt.intervals {
            if p_iv.text.trim().is_empty() || p_iv.xmax - p_iv.xmin < 0.045 { continue; }
            let children: Vec<_> = ct.intervals.iter()
                .filter(|c| !c.text.trim().is_empty() && c.xmin >= p_iv.xmin - 0.006 && c.xmax <= p_iv.xmax + 0.006)
                .collect();
            if children.len() < 2 { continue; }
            let xmin = children.first().unwrap().xmin;
            let xmax = children.last().unwrap().xmax;
            if xmax - xmin < 0.045 || xmax - xmin > 24.0 { continue; }
            let gt_cuts: Vec<f64> = children[..children.len() - 1].iter().map(|c| c.xmax).collect();
            let (classes, weights): (Vec<_>, Vec<_>) = children.iter().map(|c| infer_acoustic_class(&c.text, gran)).unzip();
            let inp = AcousticSplitInput {
                samples: &samples, sample_rate: sr, samples_origin_sec: 0.0, xmin, xmax,
                granularity: gran, duration_weights: &weights, acoustic_classes: &classes, f0_frames: None,
                pause_after_indices: &[], pinned_cuts: &[],
            };
            let k = children.len();
            let eq = AcousticSplitOutput {
                cuts: (1..k).map(|i| xmin + (i as f64 / k as f64) * (xmax - xmin)).collect(),
                confidence: 0.0, fallback_to_equal: false, speech_span: (xmin, xmax),
                cut_confidences: Vec::new(), candidate_peaks: Vec::new(),
            };
            let t0 = Instant::now();
            let rd = align_split_boundaries(&inp);
            let md = t0.elapsed().as_secs_f64() * 1000.0;
            let t1 = Instant::now();
            let r1 = align_split_boundaries_hybrid(&inp, m1);
            let m1_ms = t1.elapsed().as_secs_f64() * 1000.0;
            let t2 = Instant::now();
            let r2 = align_split_boundaries_seg_v2(&inp, m2);
            let m2_ms = t2.elapsed().as_secs_f64() * 1000.0;

            m_eq.record(&eq, &gt_cuts, 0.0);
            m_dsp.record(&rd, &gt_cuts, md);
            m_v1.record(&r1, &gt_cuts, m1_ms);
            m_v2.record(&r2, &gt_cuts, m2_ms);
        }
    }
    println!("=== LOCAL SAMPLES REGRESSION SMOKE (Secondary Reference Only) ===");
    for m in [&m_eq, &m_dsp, &m_v1, &m_v2] {
        println!("{}", m.summary_json());
    }

    println!("=== LATENCY MICRO-BENCHMARK (Native Rust Release, 1.5s slice) ===");
    let pcm_1_5s: Vec<f32> = (0..(16_000 * 3 / 2))
        .map(|i| 0.15 * ((i as f32) * 0.08).sin())
        .collect();
    let _ = m1.forward_pcm(&pcm_1_5s, 16_000);
    let _ = m2.forward_pcm(&pcm_1_5s, 16_000, None);
    let t1 = Instant::now();
    for _ in 0..20 {
        let _ = m1.forward_pcm(&pcm_1_5s, 16_000);
    }
    let ms1 = t1.elapsed().as_secs_f64() * 1000.0 / 20.0;
    let t2 = Instant::now();
    for _ in 0..20 {
        let _ = m2.forward_pcm(&pcm_1_5s, 16_000, None);
    }
    let ms2 = t2.elapsed().as_secs_f64() * 1000.0 / 20.0;
    println!(
        "{{\"acouseg1_1_5s_ms\":{:.3},\"seg2_1_5s_ms\":{:.3}}}",
        ms1, ms2
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 4 {
        eprintln!("Usage: seg_v2_bench <repo_root> <acouseg1.tgnn> <seg2.tgnn> [blind_manifest.jsonl]");
        std::process::exit(1);
    }
    let repo_root = Path::new(&args[1]);
    let b1 = fs::read(&args[2]).expect("read acouseg1.tgnn");
    let b2 = fs::read(&args[3]).expect("read seg2.tgnn");
    let m1 = MicroSegNet::from_bytes(&b1).expect("parse acouseg1");
    let m2 = SegNetV2::from_bytes(&b2).expect("parse seg2");
    eprintln!(
        "Loaded AcouSeg 1.0 ({} B) & TGrid-Seg 2.0 ({} B = {:.2} KiB)",
        b1.len(),
        b2.len(),
        b2.len() as f64 / 1024.0
    );

    if let Some(manifest) = args.get(4) {
        eval_blind_manifest(Path::new(manifest), &m1, &m2);
    }
    eval_local_samples_smoke_and_latency(repo_root, &m1, &m2);
}
