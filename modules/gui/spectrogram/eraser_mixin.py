"""
Interactive eraser tool and pitch/formant point modification mixin.
"""
import copy
import tkinter as tk
import numpy as np
import matplotlib.patches as mpatches

from modules.gui.theme_tokens import PHONTRACER_THEME


class EraserMixin:

    def _draw_animated_eraser_layers(self, renderer=None):
        if (
            self.ax2
            and self.erased_pitch_layer is not None
            and getattr(self, 'session_erased_pitch_indices', None)
        ):
            try:
                if renderer is not None:
                    self.erased_pitch_layer.draw(renderer)
                else:
                    self.ax2.draw_artist(self.erased_pitch_layer)
            except Exception:
                pass
        if self.ax:
            formant_indices = getattr(self, 'session_erased_formant_indices', None) or {}
            for curve, layer_name in (
                ("f1", "erased_f1_layer"),
                ("f2", "erased_f2_layer"),
                ("f3", "erased_f3_layer"),
            ):
                if not formant_indices.get(curve):
                    continue
                layer = getattr(self, layer_name, None)
                if layer is not None:
                    try:
                        if renderer is not None:
                            layer.draw(renderer)
                        else:
                            self.ax.draw_artist(layer)
                    except Exception:
                        pass

    def _reset_eraser_session(self):
        self.session_erased_pitch_indices = set()
        self.session_erased_formant_indices = {"f1": set(), "f2": set(), "f3": set()}
        self.session_erased_pitch_points = {}
        self.session_erased_formant_points = {"f1": {}, "f2": {}, "f3": {}}

    def _remember_erased_pitch_points(self, xs, freqs):
        points = getattr(self, 'session_erased_pitch_points', {})
        orig_freqs = (
            self.current_item.get('_orig_pitch_freqs')
            if self.current_item and '_orig_pitch_freqs' in self.current_item
            else freqs
        )
        for idx in self.session_erased_pitch_indices:
            if idx not in points and 0 <= idx < len(xs):
                val = orig_freqs[idx] if (orig_freqs is not None and idx < len(orig_freqs) and orig_freqs[idx] > 0) else freqs[idx]
                if val > 0:
                    points[idx] = (xs[idx], val)
        self.session_erased_pitch_points = points

    def _remember_erased_formant_points(self, xs, f1, f2, f3=None):
        points = getattr(self, 'session_erased_formant_points', {"f1": {}, "f2": {}, "f3": {}})
        orig_fd = self.current_item.get('_orig_formant_data', {}) if self.current_item else {}
        curves = [("f1", f1), ("f2", f2)]
        if f3 is not None:
            curves.append(("f3", f3))
        for curve, values in curves:
            curve_points = points.setdefault(curve, {})
            orig_arr = orig_fd.get(curve, values)
            for idx in self.session_erased_formant_indices.get(curve, set()):
                if idx not in curve_points and 0 <= idx < len(xs) and 0 <= idx < len(values):
                    val = orig_arr[idx] if (orig_arr is not None and idx < len(orig_arr) and not np.isnan(orig_arr[idx])) else values[idx]
                    if not np.isnan(val):
                        curve_points[idx] = (xs[idx], val)
        self.session_erased_formant_points = points

    def _update_erased_pitch_layer(self):
        if not hasattr(self, 'erased_pitch_layer') or not self.erased_pitch_layer:
            return
        points = getattr(self, 'session_erased_pitch_points', {})
        ordered_points = [points[idx] for idx in sorted(points) if idx in self.session_erased_pitch_indices]
        self.erased_pitch_layer.set_data(
            [point[0] for point in ordered_points],
            [point[1] for point in ordered_points],
        )

    def _update_erased_formant_layers(self):
        points = getattr(self, 'session_erased_formant_points', {"f1": {}, "f2": {}, "f3": {}})
        for curve, layer_name in (("f1", "erased_f1_layer"), ("f2", "erased_f2_layer"), ("f3", "erased_f3_layer")):
            layer = getattr(self, layer_name, None)
            if not layer:
                continue
            active_set = self.session_erased_formant_indices.get(curve, set())
            ordered_points = [
                points.get(curve, {})[idx]
                for idx in sorted(points.get(curve, {}))
                if idx in active_set
            ]
            offsets = np.array(ordered_points) if ordered_points else np.empty((0, 2))
            layer.set_offsets(offsets)

    def light_apply_eraser_changes(self):
        if not self.current_item:
            return

        applied_pitch = False
        applied_formant = False
        item = self.current_item

        # 提交共振峰剔除，同时保留原始坐标供红色图层持续显示
        if hasattr(self, 'session_erased_formant_indices') and (
            self.session_erased_formant_indices.get("f1")
            or self.session_erased_formant_indices.get("f2")
            or self.session_erased_formant_indices.get("f3")
        ):
            if item.get('formant_data'):
                f1 = item['formant_data']['f1']
                f2 = item['formant_data']['f2']
                f3_raw = item['formant_data'].get('f3')
            f3 = np.asarray(f3_raw, dtype=float) if f3_raw is not None else None
                self._remember_erased_formant_points(item['formant_data']['xs'], f1, f2, f3)

                for curve in ("f1", "f2", "f3"):
                    arr = item["formant_data"].get(curve)
                    if arr is None:
                        continue
                    for idx in self.session_erased_formant_indices.get(curve, set()):
                        if 0 <= idx < len(arr) and not np.isnan(arr[idx]):
                            arr[idx] = np.nan
                            applied_formant = True

        # 提交 F0 擦除，同时保留原始坐标供红色图层持续显示，并实时断开蓝色 F0 主线
        if hasattr(self, 'session_erased_pitch_indices') and self.session_erased_pitch_indices:
            if not item.get('pitch_data') and item.get('pitch'):
                pitch = item['pitch']
                item['pitch_data'] = {
                    'xs': pitch.xs(),
                    'freqs': pitch.selected_array['frequency'].copy(),
                }

            if item.get('pitch_data'):
                self._remember_erased_pitch_points(item['pitch_data']['xs'], item['pitch_data']['freqs'])
                freqs = item['pitch_data']['freqs']
                for idx in self.session_erased_pitch_indices:
                    if 0 <= idx < len(freqs) and freqs[idx] != 0.0:
                        freqs[idx] = 0.0
                        applied_pitch = True
                self._refresh_pitch_main_line_ydata()

        if applied_pitch or applied_formant:
            item['is_manual_edited'] = True
            if applied_pitch:
                item['_dirty_pitch'] = True
            if applied_formant:
                item['_dirty_formant'] = True
            if 'preview_f0' in item:
                item.pop('preview_f0')
            if 'preview_formants' in item:
                item.pop('preview_formants')
            if 'has_empty_data' in item:
                item.pop('has_empty_data')

            if self.app:
                self.app.mark_modified()

                app_params = getattr(self.app, 'last_params', {}) if self.app else {}
                if applied_formant:
                    pts = int(app_params.get('pts', 11))
                    strategy = app_params.get('formant_sample_strategy', '整段11点')
                    show_f3 = bool(item.get("show_f3", app_params.get("show_f3", False)))
                    try:
                        if show_f3:
                            res = self.app.sample_formant_points_with_f3(item, pts, strategy)
                            if isinstance(res, (tuple, list)) and len(res) == 4:
                                _, preview_f1, preview_f2, preview_f3 = res
                                item['preview_formants'] = {"f1": preview_f1, "f2": preview_f2, "f3": preview_f3}
                        else:
                            res = self.app.sample_formant_points(item, pts, strategy)
                            if isinstance(res, (tuple, list)) and len(res) == 3:
                                _, preview_f1, preview_f2 = res
                                item['preview_formants'] = {"f1": preview_f1, "f2": preview_f2}
                    except Exception:
                        pass

                panel = None
                if hasattr(self.app, 'tree_panel') and self.app.tree_panel:
                    panel = self.app.tree_panel
                elif hasattr(self.app, 'project_panel') and self.app.project_panel:
                    panel = self.app.project_panel
                if panel:
                    panel.update_item_icon(self.current_item_iid)
                    if hasattr(panel, 'update_preview'):
                        panel.update_preview()

    def apply_eraser_changes(self):
        self.light_apply_eraser_changes()
        self._reset_eraser_session()
        self.plot_item_spectrogram()

    def discard_eraser_changes(self):
        item = self.current_item
        restored_pitch = False
        restored_formant = False
        if item:
            pitch_points = getattr(self, 'session_erased_pitch_points', {}) or {}
            if pitch_points and item.get('pitch_data') and 'freqs' in item['pitch_data']:
                freqs = item['pitch_data']['freqs']
                for idx, (_t, orig_freq) in pitch_points.items():
                    if 0 <= idx < len(freqs):
                        freqs[idx] = orig_freq
                        restored_pitch = True

            formant_points = getattr(self, 'session_erased_formant_points', {}) or {}
            if formant_points and item.get('formant_data'):
                for curve, curve_points in formant_points.items():
                    arr = item['formant_data'].get(curve)
                    if arr is None or not curve_points:
                        continue
                    for idx, (_t, orig_val) in curve_points.items():
                        if 0 <= idx < len(arr):
                            arr[idx] = orig_val
                            restored_formant = True

            if restored_pitch or restored_formant:
                item.pop('preview_f0', None)
                item.pop('preview_formants', None)
                item.pop('has_empty_data', None)
                if self.app:
                    app_params = getattr(self.app, 'last_params', {}) if self.app else {}
                    if restored_formant:
                        pts = int(app_params.get('pts', 11))
                        strategy = app_params.get('formant_sample_strategy', '整段11点')
                        show_f3 = bool(item.get("show_f3", app_params.get("show_f3", False)))
                        try:
                            if show_f3:
                                res = self.app.sample_formant_points_with_f3(item, pts, strategy)
                                if isinstance(res, (tuple, list)) and len(res) == 4:
                                    _, preview_f1, preview_f2, preview_f3 = res
                                    item['preview_formants'] = {"f1": preview_f1, "f2": preview_f2, "f3": preview_f3}
                            else:
                                res = self.app.sample_formant_points(item, pts, strategy)
                                if isinstance(res, (tuple, list)) and len(res) == 3:
                                    _, preview_f1, preview_f2 = res
                                    item['preview_formants'] = {"f1": preview_f1, "f2": preview_f2}
                        except Exception:
                            pass
                    panel = getattr(self.app, 'tree_panel', None) or getattr(self.app, 'project_panel', None)
                    if panel:
                        panel.update_item_icon(self.current_item_iid)
                        if hasattr(panel, 'update_preview'):
                            panel.update_preview()

        self._reset_eraser_session()

        # 清空待擦除点图层
        if hasattr(self, 'erased_pitch_layer') and self.erased_pitch_layer:
            self.erased_pitch_layer.set_data([], [])
        if hasattr(self, 'erased_f1_layer') and self.erased_f1_layer:
            self.erased_f1_layer.set_offsets(np.empty((0, 2)))
        if hasattr(self, 'erased_f2_layer') and self.erased_f2_layer:
            self.erased_f2_layer.set_offsets(np.empty((0, 2)))
        if hasattr(self, 'erased_f3_layer') and self.erased_f3_layer:
            self.erased_f3_layer.set_offsets(np.empty((0, 2)))

        if restored_pitch or restored_formant:
            self.plot_item_spectrogram()
        else:
            self.canvas.draw_idle()

    def toggle_eraser_mode(self):
        if not self.eraser_mode and (not self.current_item or (hasattr(self, "_is_app_loading") and self._is_app_loading())):
            return
        self.eraser_mode = not self.eraser_mode
        if self.eraser_mode:
            self._reset_eraser_session()
            self.btn_eraser.configure(
                fg_color=PHONTRACER_THEME["danger_soft"][0],
                text_color=PHONTRACER_THEME["danger_text"][0],
                hover_color=PHONTRACER_THEME["danger_soft_hover"][0],
            )
            self.canvas.get_tk_widget().config(cursor="crosshair")
            self.plot_item_spectrogram()
        else:
            self.apply_eraser_changes()
            self.btn_eraser.configure(
                fg_color="#E5E7EB",
                text_color="#1F2937",
                hover_color="#D1D5DB",
            )
            self.canvas.get_tk_widget().config(cursor="arrow")
            self.update_eraser_circle(None)

    def erase_points_near(self, event):
        item = self.current_item
        if not item:
            return

        app_params = getattr(self.app, 'last_params', {}) if self.app else {}
        mode = item.get('analysis_mode', app_params.get('analysis_mode', 'f0'))

        if mode == 'formant':
            if event.inaxes != self.ax:
                return
            if not item.get('formant_data'):
                return

            xs = np.asarray(item['formant_data']['xs'])
            f1 = np.asarray(item['formant_data']['f1'], dtype=float)
            f2 = np.asarray(item['formant_data']['f2'], dtype=float)
            if len(xs) == 0:
                return

            xlim = self.ax.get_xlim()
            x_min, x_max = (xlim[0], xlim[1]) if xlim[0] <= xlim[1] else (xlim[1], xlim[0])
            lo = max(0, int(np.searchsorted(xs, x_min, side='left')) - 1)
            hi = min(len(xs), int(np.searchsorted(xs, x_max, side='right')) + 1)
            if lo >= hi:
                return
            xs_win = xs[lo:hi]

            show_f3 = bool(item.get("show_f3", app_params.get("show_f3", False)))
            f3 = item['formant_data'].get('f3')

            candidate_curves = [("f1", f1), ("f2", f2)]
            if show_f3 and f3 is not None:
                candidate_curves.append(("f3", f3))

            best_curve = None
            best_idx = -1
            best_dist2 = np.inf
            radius2 = float(self.erase_radius) ** 2

            use_linear_affine = (
                self.ax.get_xscale() == 'linear' and self.ax.get_yscale() == 'linear'
            )
            if use_linear_affine:
                ref_pix = self.ax.transData.transform(np.array([[0.0, 0.0], [1.0, 1.0]]))
                ox, oy = float(ref_pix[0, 0]), float(ref_pix[0, 1])
                sx = float(ref_pix[1, 0]) - ox
                sy = float(ref_pix[1, 1]) - oy
                dx = (ox + xs_win * sx) - event.x
                dx2 = dx * dx

            for curve, values in candidate_curves:
                erased_set = self.session_erased_formant_indices.get(curve)
                if erased_set:
                    temp = np.array(values[lo:hi], dtype=float, copy=True)
                    for idx in erased_set:
                        if lo <= idx < hi:
                            temp[idx - lo] = np.nan
                else:
                    temp = values[lo:hi]

                nan_mask = np.isnan(temp)
                if use_linear_affine:
                    dy = (oy + temp * sy) - event.y
                    dist2 = dx2 + dy * dy
                    dist2[nan_mask] = np.inf
                else:
                    clean = np.where(nan_mask, 0.0, temp)
                    pixels = self.ax.transData.transform(np.column_stack((xs_win, clean)))
                    ddx = pixels[:, 0] - event.x
                    ddy = pixels[:, 1] - event.y
                    dist2 = ddx * ddx + ddy * ddy
                    dist2[nan_mask] = np.inf

                local_idx = int(np.argmin(dist2)) if len(dist2) > 0 else -1
                if local_idx >= 0 and dist2[local_idx] < best_dist2:
                    best_curve = curve
                    best_idx = lo + local_idx
                    best_dist2 = float(dist2[local_idx])

            if best_idx >= 0 and best_dist2 <= radius2:
                self.session_erased_formant_indices[best_curve].add(best_idx)
                self._remember_erased_formant_points(xs, f1, f2, f3 if show_f3 else None)
                self._update_erased_formant_layers()
                if not self._blit_overlays():
                    self.canvas.draw_idle()
        else:
            if event.inaxes != self.ax2:
                return

            if not item.get('pitch_data') and item.get('pitch'):
                pitch = item['pitch']
                item['pitch_data'] = {
                    'xs': pitch.xs(),
                    'freqs': pitch.selected_array['frequency'].copy(),
                }

            if not item.get('pitch_data'):
                return

            xs = np.asarray(item['pitch_data']['xs'])
            freqs = item['pitch_data']['freqs']
            if len(xs) == 0:
                return

            xlim = self.ax2.get_xlim()
            x_min, x_max = (xlim[0], xlim[1]) if xlim[0] <= xlim[1] else (xlim[1], xlim[0])
            lo = max(0, int(np.searchsorted(xs, x_min, side='left')) - 1)
            hi = min(len(xs), int(np.searchsorted(xs, x_max, side='right')) + 1)
            if lo >= hi:
                return

            xs_win = xs[lo:hi]
            freqs_win = freqs[lo:hi]
            pts_data = np.column_stack((xs_win, freqs_win))
            pts_pixels = self.ax2.transData.transform(pts_data)

            dists = np.hypot(pts_pixels[:, 0] - event.x, pts_pixels[:, 1] - event.y)

            erase_radius = self.erase_radius
            mask_to_erase = (dists <= erase_radius) & (freqs_win > 0)

            if np.any(mask_to_erase):
                erased_indices = np.where(mask_to_erase)[0] + lo
                self.session_erased_pitch_indices.update(erased_indices)

                # 先保存原始点坐标，再实时断开蓝色 F0 主线并更新红色待擦除图层
                self._remember_erased_pitch_points(xs, freqs)
                self._refresh_pitch_main_line_ydata()
                if hasattr(self, 'erased_pitch_layer') and self.erased_pitch_layer:
                    self._update_erased_pitch_layer()
                if not self._blit_overlays():
                    self.canvas.draw_idle()

    def restore_points_near(self, event):
        item = self.current_item
        if not item or event.x is None or event.y is None:
            return

        app_params = getattr(self.app, 'last_params', {}) if self.app else {}
        mode = item.get('analysis_mode', app_params.get('analysis_mode', 'f0'))

        if mode == 'formant':
            if event.inaxes != self.ax or not item.get('formant_data'):
                return
            xs = item['formant_data']['xs']
            orig_fd = item.get('_orig_formant_data', {})
            restored_any = False
            for curve in ("f1", "f2", "f3"):
                arr = item['formant_data'].get(curve)
                if arr is None:
                    continue
                orig_arr = orig_fd.get(curve)
                remembered = self.session_erased_formant_points.get(curve, {})
                cand_indices = set(self.session_erased_formant_indices.get(curve, set())) | set(remembered.keys())
                if orig_arr is not None:
                    cand_indices |= set(np.where(np.isnan(arr) & ~np.isnan(orig_arr))[0].tolist())
                for idx in list(cand_indices):
                    if not (0 <= idx < len(xs)):
                        continue
                    orig_val = remembered.get(idx, (None, None))[1]
                    if orig_val is None and orig_arr is not None and idx < len(orig_arr):
                        orig_val = orig_arr[idx]
                    if orig_val is None or np.isnan(orig_val):
                        continue
                    px, py = self.ax.transData.transform((xs[idx], orig_val))
                    if np.hypot(px - event.x, py - event.y) <= self.erase_radius:
                        arr[idx] = orig_val
                        self.session_erased_formant_indices.get(curve, set()).discard(idx)
                        remembered.pop(idx, None)
                        restored_any = True
            if restored_any:
                self._update_erased_formant_layers()
                self.canvas.draw_idle()
        else:
            if event.inaxes != self.ax2 or not item.get('pitch_data'):
                return
            xs = item['pitch_data']['xs']
            freqs = item['pitch_data']['freqs']
            orig_freqs = item.get('_orig_pitch_freqs')
            remembered = getattr(self, 'session_erased_pitch_points', {})
            cand_indices = set(self.session_erased_pitch_indices) | set(remembered.keys())
            if orig_freqs is not None and len(orig_freqs) == len(freqs):
                cand_indices |= set(np.where((freqs == 0) & (orig_freqs > 0))[0].tolist())
            restored_any = False
            for idx in list(cand_indices):
                if not (0 <= idx < len(xs)):
                    continue
                orig_val = remembered.get(idx, (None, None))[1]
                if orig_val is None and orig_freqs is not None and idx < len(orig_freqs):
                    orig_val = orig_freqs[idx]
                if orig_val is None or orig_val <= 0:
                    continue
                px, py = self.ax2.transData.transform((xs[idx], orig_val))
                if np.hypot(px - event.x, py - event.y) <= self.erase_radius:
                    freqs[idx] = orig_val
                    self.session_erased_pitch_indices.discard(idx)
                    remembered.pop(idx, None)
                    restored_any = True
            if restored_any:
                self._refresh_pitch_main_line_ydata()
                self._update_erased_pitch_layer()
                if not self._blit_overlays():
                    self.canvas.draw_idle()

    def update_eraser_circle(self, event=None):
        app_params = getattr(self.app, 'last_params', {}) if self.app else {}
        mode = 'f0'
        if self.current_item is not None:
            mode = self.current_item.get('analysis_mode', app_params.get('analysis_mode', 'f0'))
        else:
            mode = app_params.get('analysis_mode', 'f0')
        target_ax = self.ax if mode == 'formant' else self.ax2

        if not self.eraser_mode or not target_ax:
            if self.eraser_circle:
                try:
                    self.eraser_circle.remove()
                except Exception:
                    pass
                self.eraser_circle = None
                if not self._blit_overlays():
                    self.canvas.draw_idle()
            return

        if event is None or event.x is None or event.y is None or event.inaxes != target_ax:
            if self.eraser_circle:
                self.eraser_circle.set_visible(False)
                if not self._blit_overlays():
                    self.canvas.draw_idle()
            return

        if self.eraser_circle is None or self.eraser_circle not in target_ax.patches:
            from matplotlib.patches import Circle
            self.eraser_circle = Circle(
                (event.x, event.y),
                radius=self.erase_radius,
                fill=True,
                facecolor='#FEE2E2',
                edgecolor='#EF4444',
                alpha=0.4,
                linewidth=1.5,
                transform=None,
                zorder=100,
                animated=True,
            )
            target_ax.add_patch(self.eraser_circle)
        else:
            self.eraser_circle.set_center((event.x, event.y))
            self.eraser_circle.set_radius(self.erase_radius)
            self.eraser_circle.set_visible(True)

        if not self._blit_overlays():
            self.canvas.draw_idle()

    def update_eraser_button_text(self):
        if not hasattr(self, 'btn_eraser') or not self.btn_eraser:
            return
        app_params = getattr(self.app, 'last_params', {}) if self.app else {}
        if self.current_item is not None:
            mode = self.current_item.get('analysis_mode', app_params.get('analysis_mode', 'f0'))
        else:
            mode = app_params.get('analysis_mode', 'f0')
        if mode == 'formant':
            self.btn_eraser.configure(text="剔除点")
        else:
            self.btn_eraser.configure(text="橡皮擦")

    def toggle_eraser_single_click_mode(self):
        self.eraser_single_click_mode = not getattr(self, 'eraser_single_click_mode', False)
        if self.eraser_single_click_mode and not self.eraser_mode:
            self.toggle_eraser_mode()
        if hasattr(self, 'btn_eraser_click_mode') and self.btn_eraser_click_mode:
            if self.eraser_single_click_mode:
                self.btn_eraser_click_mode.configure(
                    text="单点:开",
                    fg_color="#DBEAFE",
                    text_color="#1D4ED8",
                    hover_color="#BFDBFE",
                )
            else:
                self.btn_eraser_click_mode.configure(
                    text="单点:关",
                    fg_color="#E5E7EB",
                    text_color="#1F2937",
                    hover_color="#D1D5DB",
                )
        if hasattr(self, '_set_a11y_status'):
            self._set_a11y_status(
                "单点擦除/恢复: 开启 (单击切换)" if self.eraser_single_click_mode else "单点擦除/恢复: 关闭"
            )
        return self.eraser_single_click_mode

    def adjust_erase_radius(self, delta, event=None):
        self.erase_radius = max(3.0, min(100.0, float(self.erase_radius) + float(delta)))
        if hasattr(self, 'lbl_erase_radius') and self.lbl_erase_radius:
            self.lbl_erase_radius.configure(text=f"半径:{int(round(self.erase_radius))}")
        if (
            self.eraser_mode
            and event is not None
            and getattr(event, 'x', None) is not None
            and getattr(event, 'y', None) is not None
            and getattr(event, 'inaxes', None) is not None
        ):
            self.update_eraser_circle(event)
        if hasattr(self, '_set_a11y_status'):
            self._set_a11y_status(f"橡皮擦半径: {int(round(self.erase_radius))}px")
        return self.erase_radius

    def _get_analysis_mode(self):
        app_params = getattr(self.app, 'last_params', {}) if self.app else {}
        if self.current_item is not None:
            return self.current_item.get('analysis_mode', app_params.get('analysis_mode', 'f0'))
        return app_params.get('analysis_mode', 'f0')

    def _ensure_pitch_data(self, item):
        if not item:
            return False
        if not item.get('pitch_data') and item.get('pitch'):
            pitch = item['pitch']
            item['pitch_data'] = {
                'xs': pitch.xs(),
                'freqs': pitch.selected_array['frequency'].copy(),
            }
        if item.get('pitch_data') and 'freqs' in item['pitch_data'] and '_orig_pitch_freqs' not in item:
            item['_orig_pitch_freqs'] = np.array(item['pitch_data']['freqs'], copy=True)
        return bool(item.get('pitch_data'))

    def _ensure_formant_backup(self, item):
        if not item or not item.get('formant_data'):
            return False
        if '_orig_formant_data' not in item:
            item['_orig_formant_data'] = {
                k: np.array(v, copy=True)
                for k, v in item['formant_data'].items()
                if isinstance(v, np.ndarray)
            }
        return True

    def toggle_point_near(self, event):
        """Single-pointer click toggle: erase active point or restore erased point without dragging."""
        item = self.current_item
        if not item or event is None or event.x is None or event.y is None:
            return False
        mode = self._get_analysis_mode()

        if mode == 'formant':
            if event.inaxes != self.ax or not self._ensure_formant_backup(item):
                return False
            xs = np.asarray(item['formant_data']['xs'])
            if len(xs) == 0:
                return False
            app_params = getattr(self.app, 'last_params', {}) if self.app else {}
            show_f3 = bool(item.get("show_f3", app_params.get("show_f3", False)))
            curves = ["f1", "f2"] + (["f3"] if show_f3 and item['formant_data'].get('f3') is not None else [])
            orig_fd = item.get('_orig_formant_data', {})

            best = None  # (dist, curve, idx, is_erased)
            for curve in curves:
                arr = item['formant_data'].get(curve)
                if arr is None:
                    continue
                orig_arr = orig_fd.get(curve)
                remembered = self.session_erased_formant_points.get(curve, {})
                erased_set = self.session_erased_formant_indices.get(curve, set())
                for idx in range(len(xs)):
                    is_erased = (idx in erased_set) or np.isnan(arr[idx])
                    val = None
                    if not is_erased:
                        val = arr[idx]
                    else:
                        if idx in remembered:
                            val = remembered[idx][1]
                        elif orig_arr is not None and idx < len(orig_arr) and not np.isnan(orig_arr[idx]):
                            val = orig_arr[idx]
                    if val is None or np.isnan(val):
                        continue
                    px, py = self.ax.transData.transform((xs[idx], val))
                    dist = float(np.hypot(px - event.x, py - event.y))
                    if dist <= self.erase_radius and (best is None or dist < best[0]):
                        best = (dist, curve, idx, is_erased)
            if best is None:
                return False
            _, curve, idx, is_erased = best
            self.selected_formant_curve = curve
            self.selected_point_index = idx
            return self.toggle_selected_point("restore" if is_erased else "erase")

        if event.inaxes != self.ax2 or not self._ensure_pitch_data(item):
            return False
        xs = np.asarray(item['pitch_data']['xs'])
        freqs = item['pitch_data']['freqs']
        if len(xs) == 0:
            return False
        orig_freqs = item.get('_orig_pitch_freqs')
        remembered = getattr(self, 'session_erased_pitch_points', {})

        best = None  # (dist, idx, is_erased)
        for idx in range(len(xs)):
            is_erased = (idx in self.session_erased_pitch_indices) or (freqs[idx] <= 0)
            val = None
            if not is_erased and freqs[idx] > 0:
                val = freqs[idx]
            else:
                if idx in remembered:
                    val = remembered[idx][1]
                elif orig_freqs is not None and idx < len(orig_freqs) and orig_freqs[idx] > 0:
                    val = orig_freqs[idx]
            if val is None or val <= 0:
                continue
            px, py = self.ax2.transData.transform((xs[idx], val))
            dist = float(np.hypot(px - event.x, py - event.y))
            if dist <= self.erase_radius and (best is None or dist < best[0]):
                best = (dist, idx, is_erased)
        if best is None:
            return False
        _, idx, is_erased = best
        self.selected_point_index = idx
        return self.toggle_selected_point("restore" if is_erased else "erase")

    def _get_steppable_point_indices(self):
        item = self.current_item
        if not item:
            return []
        mode = self._get_analysis_mode()
        if mode == 'formant':
            if not self._ensure_formant_backup(item):
                return []
            curve = getattr(self, 'selected_formant_curve', 'f1')
            arr = item['formant_data'].get(curve)
            if arr is None:
                return []
            orig_arr = item.get('_orig_formant_data', {}).get(curve)
            remembered = self.session_erased_formant_points.get(curve, {})
            indices = []
            for idx in range(len(arr)):
                has_val = (not np.isnan(arr[idx])) or (idx in remembered) or (
                    orig_arr is not None and idx < len(orig_arr) and not np.isnan(orig_arr[idx])
                )
                if has_val:
                    indices.append(idx)
            return indices

        if not self._ensure_pitch_data(item):
            return []
        freqs = item['pitch_data']['freqs']
        orig_freqs = item.get('_orig_pitch_freqs')
        remembered = getattr(self, 'session_erased_pitch_points', {})
        indices = []
        for idx in range(len(freqs)):
            has_val = (np.isfinite(freqs[idx]) and freqs[idx] > 0) or (idx in remembered) or (
                orig_freqs is not None and idx < len(orig_freqs) and np.isfinite(orig_freqs[idx]) and orig_freqs[idx] > 0
            )
            if has_val:
                indices.append(idx)
        return indices

    def _get_selected_point_coords(self):
        item = self.current_item
        idx = getattr(self, 'selected_point_index', None)
        if not item or idx is None:
            return None
        mode = self._get_analysis_mode()
        if mode == 'formant':
            fd = item.get('formant_data')
            if not fd:
                return None
            xs = fd.get('xs')
            curve = getattr(self, 'selected_formant_curve', 'f1')
            arr = fd.get(curve)
            if xs is None or arr is None or not (0 <= idx < len(xs)):
                return None
            is_erased = (idx in self.session_erased_formant_indices.get(curve, set())) or bool(np.isnan(arr[idx]))
            val = arr[idx] if not is_erased else self.session_erased_formant_points.get(curve, {}).get(idx, (None, None))[1]
            if val is None or np.isnan(val):
                orig_arr = item.get('_orig_formant_data', {}).get(curve)
                if orig_arr is not None and idx < len(orig_arr) and not np.isnan(orig_arr[idx]):
                    val = orig_arr[idx]
            if val is None or np.isnan(val):
                return None
            return (float(xs[idx]), float(val), is_erased, curve.upper())

        if not self._ensure_pitch_data(item):
            return None
        xs = item['pitch_data']['xs']
        freqs = item['pitch_data']['freqs']
        if not (0 <= idx < len(xs)):
            return None
        is_erased = (idx in self.session_erased_pitch_indices) or (freqs[idx] <= 0)
        val = freqs[idx] if not is_erased else getattr(self, 'session_erased_pitch_points', {}).get(idx, (None, None))[1]
        if val is None or val <= 0:
            orig_freqs = item.get('_orig_pitch_freqs')
            if orig_freqs is not None and idx < len(orig_freqs) and orig_freqs[idx] > 0:
                val = orig_freqs[idx]
        if val is None or val <= 0:
            return None
        return (float(xs[idx]), float(val), is_erased, "F0")

    def _update_selected_point_marker(self, redraw=True):
        if self.selected_point_marker is not None:
            try:
                self.selected_point_marker.remove()
            except Exception:
                pass
            self.selected_point_marker = None

        coords = self._get_selected_point_coords()
        if coords is None:
            if redraw and self.canvas:
                self.canvas.draw_idle()
            return
        t_val, f_val, is_erased, _label = coords
        target_ax = self.ax if self._get_analysis_mode() == 'formant' else self.ax2
        if target_ax is None:
            return
        face_col = '#EF4444' if is_erased else '#F59E0B'
        self.selected_point_marker = target_ax.plot(
            [t_val],
            [f_val],
            marker='o',
            markersize=9,
            markerfacecolor=face_col,
            markeredgecolor='#111827',
            markeredgewidth=1.8,
            zorder=15,
        )[0]
        if redraw and self.canvas:
            self.canvas.draw_idle()

    def step_selected_point(self, direction=1, step_count=1):
        indices = self._get_steppable_point_indices()
        if not indices:
            return None
        cur = getattr(self, 'selected_point_index', None)
        if cur in indices:
            pos = indices.index(cur)
            next_pos = max(0, min(len(indices) - 1, pos + (step_count if direction >= 0 else -step_count)))
            next_idx = indices[next_pos]
        else:
            mode = self._get_analysis_mode()
            xs = (
                np.asarray(self.current_item['formant_data']['xs'])
                if mode == 'formant'
                else np.asarray(self.current_item['pitch_data']['xs'])
            )
            ref_t = self.cursor_x if self.cursor_x is not None else float(self.current_item.get('start', xs[indices[0]]))
            nearest_pos = int(np.argmin(np.abs(xs[indices] - ref_t)))
            next_idx = indices[nearest_pos]

        self.selected_point_index = int(next_idx)
        coords = self._get_selected_point_coords()
        if coords is not None:
            t_val, f_val, is_erased, kind = coords
            self._set_cursor_position(t_val)
            if self.ax:
                cur_s, cur_e = self.ax.get_xlim()
                if t_val < cur_s or t_val > cur_e:
                    self._pan_viewport_to_center(t_val)
            self._update_selected_point_marker(redraw=True)
            state_txt = "已擦除" if is_erased else "有效"
            if hasattr(self, '_set_a11y_status'):
                self._set_a11y_status(f"{kind}点 #{next_idx} ({t_val:.3f}s, {f_val:.1f}Hz, {state_txt})")
        return self.selected_point_index

    def cycle_selected_formant_curve(self):
        item = self.current_item
        app_params = getattr(self.app, 'last_params', {}) if self.app else {}
        show_f3 = bool(item.get("show_f3", app_params.get("show_f3", False))) if item else False
        order = ["f1", "f2", "f3"] if show_f3 else ["f1", "f2"]
        cur = getattr(self, 'selected_formant_curve', 'f1')
        next_curve = order[(order.index(cur) + 1) % len(order)] if cur in order else "f1"
        self.selected_formant_curve = next_curve
        self._update_selected_point_marker(redraw=True)
        if hasattr(self, '_set_a11y_status'):
            self._set_a11y_status(f"共振峰目标曲线: {next_curve.upper()}")
        return next_curve

    def toggle_selected_point(self, action="toggle"):
        """Erase, restore, or toggle the currently selected F0 or formant frame point."""
        item = self.current_item
        if not item:
            return False
        if getattr(self, 'selected_point_index', None) is None:
            if self.step_selected_point(1) is None:
                return False
        idx = int(self.selected_point_index)
        mode = self._get_analysis_mode()

        if mode == 'formant':
            if not self._ensure_formant_backup(item):
                return False
            curve = getattr(self, 'selected_formant_curve', 'f1')
            xs = item['formant_data']['xs']
            arr = item['formant_data'].get(curve)
            if arr is None or not (0 <= idx < len(arr)):
                return False
            orig_arr = item.get('_orig_formant_data', {}).get(curve)
            remembered = self.session_erased_formant_points.setdefault(curve, {})
            erased_set = self.session_erased_formant_indices.setdefault(curve, set())
            is_erased = (idx in erased_set) or bool(np.isnan(arr[idx]))

            do_restore = (action == "restore") or (action == "toggle" and is_erased)
            if do_restore:
                orig_val = remembered.get(idx, (None, None))[1]
                if (orig_val is None or np.isnan(orig_val)) and orig_arr is not None and idx < len(orig_arr):
                    orig_val = orig_arr[idx]
                if orig_val is None or np.isnan(orig_val):
                    return False
                self._push_undo_state()
                arr[idx] = orig_val
                erased_set.discard(idx)
                remembered.pop(idx, None)
                item['is_manual_edited'] = True
                item['_dirty_formant'] = True
                item.pop('preview_formants', None)
                self._update_erased_formant_layers()
                self._update_selected_point_marker(redraw=False)
                if self.canvas:
                    self.canvas.draw_idle()
                if hasattr(self, '_set_a11y_status'):
                    self._set_a11y_status(f"已恢复 {curve.upper()} 点 #{idx} ({xs[idx]:.3f}s)")
                if self.app:
                    self.app.mark_modified()
                    panel = getattr(self.app, 'tree_panel', None) or getattr(self.app, 'project_panel', None)
                    if panel:
                        panel.update_item_icon(self.current_item_iid)
                        if hasattr(panel, 'update_preview'):
                            panel.update_preview()
                return True
            else:
                if is_erased:
                    return False
                self._push_undo_state()
                remembered[idx] = (xs[idx], float(arr[idx]))
                erased_set.add(idx)
                self._update_erased_formant_layers()
                self.light_apply_eraser_changes()
                self._update_selected_point_marker(redraw=False)
                if self.canvas:
                    self.canvas.draw_idle()
                if hasattr(self, '_set_a11y_status'):
                    self._set_a11y_status(f"已擦除 {curve.upper()} 点 #{idx} ({xs[idx]:.3f}s)")
                return True

        # F0 mode
        if not self._ensure_pitch_data(item):
            return False
        xs = item['pitch_data']['xs']
        freqs = item['pitch_data']['freqs']
        if not (0 <= idx < len(freqs)):
            return False
        orig_freqs = item.get('_orig_pitch_freqs')
        remembered = getattr(self, 'session_erased_pitch_points', {})
        is_erased = (idx in self.session_erased_pitch_indices) or (freqs[idx] <= 0)

        do_restore = (action == "restore") or (action == "toggle" and is_erased)
        if do_restore:
            orig_val = remembered.get(idx, (None, None))[1]
            if (orig_val is None or orig_val <= 0) and orig_freqs is not None and idx < len(orig_freqs):
                orig_val = orig_freqs[idx]
            if orig_val is None or orig_val <= 0:
                return False
            self._push_undo_state()
            freqs[idx] = float(orig_val)
            self.session_erased_pitch_indices.discard(idx)
            remembered.pop(idx, None)
            item['is_manual_edited'] = True
            item['_dirty_pitch'] = True
            item.pop('preview_f0', None)
            self._refresh_pitch_main_line_ydata()
            self._update_erased_pitch_layer()
            self._refresh_anomaly_layer()
            self._update_selected_point_marker(redraw=False)
            if self.canvas:
                self.canvas.draw_idle()
            if hasattr(self, '_set_a11y_status'):
                self._set_a11y_status(f"已恢复 F0 点 #{idx} ({xs[idx]:.3f}s, {float(orig_val):.1f}Hz)")
            if self.app:
                self.app.mark_modified()
                panel = getattr(self.app, 'tree_panel', None) or getattr(self.app, 'project_panel', None)
                if panel:
                    panel.update_item_icon(self.current_item_iid)
                    if hasattr(panel, 'update_preview'):
                        panel.update_preview()
            return True
        else:
            if is_erased:
                return False
            self._push_undo_state()
            remembered[idx] = (xs[idx], float(freqs[idx]))
            self.session_erased_pitch_points = remembered
            self.session_erased_pitch_indices.add(idx)
            self._update_erased_pitch_layer()
            self.light_apply_eraser_changes()
            self._refresh_pitch_main_line_ydata()
            self._refresh_anomaly_layer()
            self._update_selected_point_marker(redraw=False)
            if self.canvas:
                self.canvas.draw_idle()
            if hasattr(self, '_set_a11y_status'):
                self._set_a11y_status(f"已擦除 F0 点 #{idx} ({xs[idx]:.3f}s)")
            return True

