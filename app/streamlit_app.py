"""
app/streamlit_app.py
SmearScope Lab Testing Interface:
- RBC Morphology (12-Class Chula model)
- Malaria Screening (Dual-Head Species + Form Stage model)
- Multi-Field Case Aggregation + Phone Eyepiece Converter
Research Use Only - Not for standalone clinical diagnosis.
"""

import sys
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import cfg
from app.cropper import convert_phone_eyepiece_to_chula, detect_and_crop_rbcs, match_chula_stain

DEFAULT_RBC_ONNX = ROOT / "model_training/v05_leakage_free/smearscope_deploy.onnx"
DEFAULT_MALARIA_ONNX = ROOT / "model_training/malaria_v01/malaria_deploy.onnx"

MALARIA_SPECIES = ["falciparum", "malariae", "ovale", "uninfected", "vivax"]
MALARIA_STAGES = ["gametocyte", "ring", "schizont", "trophozoite", "uninfected"]

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

st.set_page_config(page_title="SmearScope Lab Tester", layout="wide")


@st.cache_resource
def load_onnx_session(model_path: str):
    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    return sess, sess.get_inputs()[0].name


def preprocess_batch(crops_bgr: list[np.ndarray], img_size: int = 224) -> np.ndarray:
    batch = []
    for bgr in crops_bgr:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
        norm = (resized.astype(np.float32) / 255.0 - MEAN) / STD
        batch.append(np.transpose(norm, (2, 0, 1)))
    return np.stack(batch, axis=0).astype(np.float32)


def softmax_batch(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_l = np.exp(shifted)
    return exp_l / np.sum(exp_l, axis=1, keepdims=True)


st.title("SmearScope — Hematology & Malaria Lab Tester")
st.warning(
    "Research Use Only (Validation Testing). Do not use for standalone clinical diagnosis.",
    icon="⚠️",
)

with st.sidebar:
    st.header("Analysis Mode & Models")
    analysis_mode = st.radio(
        "Analysis Mode",
        [
            "RBC Morphology (12-Class)",
            "Malaria Screening (Species + Stage)",
            "Combined (RBC Morphology + Malaria)",
        ],
    )
    use_rbc = analysis_mode != "Malaria Screening (Species + Stage)"
    use_malaria = analysis_mode != "RBC Morphology (12-Class)"

    if use_rbc:
        rbc_model_path = st.text_input("RBC ONNX Path", value=str(DEFAULT_RBC_ONNX))
        conf_thresh = st.slider("RBC Uncertain Threshold", 0.30, 0.95, 0.65, 0.05)
    if use_malaria:
        malaria_model_path = st.text_input("Malaria ONNX Path", value=str(DEFAULT_MALARIA_ONNX))
        malaria_thresh = st.slider("Suspected Parasite Threshold", 0.15, 0.90, 0.35, 0.05)

    st.divider()
    st.header("Input & Cropper Settings")
    input_mode = st.radio(
        "Input Type",
        [
            "Full Blood Smear (Auto-Crop RBCs)",
            "Phone / Eyepiece Photo (Convert → Chula)",
            "Already Cropped Single RBC(s)",
        ],
    )

    if input_mode != "Already Cropped Single RBC(s)":
        is_phone = input_mode.startswith("Phone")
        if is_phone:
            fov_margin = st.slider("Eyepiece Circle Inner Margin", 0.70, 0.95, 0.88, 0.02)
            stain_match = st.checkbox("Match Chula Stain Colors (LAB)", value=use_rbc)
            custom_crop = 96
            crop_scale_factor = 2.25
        else:
            stain_match = st.checkbox("Match Chula Stain Colors (LAB)", value=use_rbc)
            crop_mode = st.radio("Crop Scale", ["Auto-Calibrate to Smear RBC Size", "Fixed 96×96 px (Chula Scale)"])
            custom_crop = None if crop_mode.startswith("Auto") else 96
            crop_scale_factor = st.slider("Crop Multiplier (× RBC Diameter)", 1.0, 2.8, 2.25, 0.05)

        rim_sensitivity = st.slider("Pale Rim Sensitivity", 0.35, 1.00, 0.65, 0.05)
        min_contrast = st.slider("Min Cell Contrast vs Plasma", 8, 40, 10, 2)
        split_touching = st.checkbox("Split Touching RBC Clumps", value=True)
        filter_wbc = st.checkbox("Filter Dark Purple WBC Nuclei", value=(not use_malaria))
        min_area = st.slider("Min Candidate Area (px²)", 100, 1000, 250, 50)
        show_mask = st.checkbox("Show Segmentation Mask (Debug)", value=False)

if use_rbc and not Path(rbc_model_path).exists():
    st.error(f"RBC ONNX model not found at `{rbc_model_path}`.")
    st.stop()
if use_malaria and not Path(malaria_model_path).exists():
    st.error(f"Malaria ONNX model not found at `{malaria_model_path}`.")
    st.stop()

rbc_sess, rbc_inp = load_onnx_session(rbc_model_path) if use_rbc else (None, None)
mal_sess, mal_inp = load_onnx_session(malaria_model_path) if use_malaria else (None, None)
rbc_classes = sorted(cfg.classes)

if use_malaria:
    st.caption(
        "Malaria v01 covers **P. falciparum, P. vivax, Uninfected** + **Ring, Trophozoite, Schizont, Gametocyte** (*P. ovale* & *P. malariae* require MP-IDB training)."
    )

uploaded_files = st.file_uploader(
    "Upload cropped RBC image(s)" if input_mode.startswith("Already") else "Upload 1 or multiple smear fields (Multi-Field Case Mode)",
    type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"],
    accept_multiple_files=True,
)

if not uploaded_files:
    st.info("Upload one or more blood smear images to begin.")
    st.stop()

if not input_mode.startswith("Already"):
    all_rows = []
    all_cells = []
    field_views = []

    with st.spinner("Detecting, cropping, and running ONNX inference across uploaded fields..."):
        for uf in uploaded_files:
            file_bytes = np.asarray(bytearray(uf.read()), dtype=np.uint8)
            bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            if bgr is None:
                continue

            work_bgr = bgr
            converted_bgr = None
            if input_mode.startswith("Phone"):
                work_bgr, _ = convert_phone_eyepiece_to_chula(
                    bgr, fov_margin=fov_margin, target_cell_diam=42.0, apply_stain_match=False
                )
                converted_bgr = match_chula_stain(work_bgr) if stain_match else work_bgr

            cells, used_crop, seg_mask, view_bgr = detect_and_crop_rbcs(
                work_bgr,
                crop_size=custom_crop,
                auto_scale_crop=(custom_crop is None),
                crop_scale_factor=crop_scale_factor,
                stain_match=stain_match,
                split_touching=split_touching,
                rim_sensitivity=rim_sensitivity,
                min_contrast=min_contrast,
                filter_wbc=filter_wbc,
                min_area_px=min_area,
            )
            if not cells:
                continue

            if use_rbc:
                rbc_x = preprocess_batch([c.crop_bgr for c in cells], img_size=cfg.img_size)
                rbc_probs = softmax_batch(rbc_sess.run(None, {rbc_inp: rbc_x})[0])
            if use_malaria:
                mal_x = preprocess_batch([c.malaria_crop_bgr for c in cells], img_size=cfg.img_size)
                sp_logits, st_logits = mal_sess.run(None, {mal_inp: mal_x})
                sp_probs = softmax_batch(sp_logits)
                st_probs = softmax_batch(st_logits)

            annotated = view_bgr.copy()
            uninf_sp_idx = MALARIA_SPECIES.index("uninfected")
            uninf_st_idx = MALARIA_STAGES.index("uninfected")
            inf_sp_indices = [i for i, s in enumerate(MALARIA_SPECIES) if s != "uninfected"]
            inf_st_indices = [i for i, s in enumerate(MALARIA_STAGES) if s != "uninfected"]

            for i, cell in enumerate(cells):
                global_id = len(all_cells)
                row = {"global_id": global_id, "field": uf.name, "cell_id": cell.cell_id, "cx": cell.cx, "cy": cell.cy}
                label_txt = f"#{global_id}"
                box_color = (0, 200, 0)

                if use_rbc:
                    p = rbc_probs[i]
                    idx = int(np.argmax(p))
                    conf = float(p[idx])
                    pred_cls = rbc_classes[idx]
                    flagged = conf < conf_thresh
                    row["rbc_prediction"] = pred_cls
                    row["rbc_confidence"] = round(conf, 4)
                    row["rbc_status"] = "Review (Low Conf)" if flagged else "Confident"
                    label_txt += f":{pred_cls[:4]} {conf:.2f}"
                    box_color = (0, 200, 0) if pred_cls == "normal" and not flagged else (0, 165, 255) if flagged else (0, 0, 230)

                if use_malaria:
                    spp, stp = sp_probs[i], st_probs[i]
                    p_inf = float(0.5 * ((1.0 - spp[uninf_sp_idx]) + (1.0 - stp[uninf_st_idx])))
                    best_inf_sp = max(inf_sp_indices, key=lambda k: spp[k])
                    best_inf_st = max(inf_st_indices, key=lambda k: stp[k])
                    is_pos = p_inf >= malaria_thresh
                    row["malaria_status"] = "Suspected Parasite" if is_pos else "Uninfected"
                    row["p_infected"] = round(p_inf, 4)
                    row["malaria_species"] = MALARIA_SPECIES[best_inf_sp] if is_pos else "uninfected"
                    row["species_conf"] = round(float(spp[best_inf_sp] if is_pos else spp[uninf_sp_idx]), 4)
                    row["malaria_stage"] = MALARIA_STAGES[best_inf_st] if is_pos else "uninfected"
                    row["stage_conf"] = round(float(stp[best_inf_st] if is_pos else stp[uninf_st_idx]), 4)
                    if is_pos:
                        box_color = (255, 0, 200)  # Bright magenta highlight for suspected malaria
                        label_txt = f"#{global_id}:PAR({row['malaria_species'][:3]}/{row['malaria_stage'][:4]}) {p_inf:.2f}"
                    elif not use_rbc:
                        box_color = (0, 200, 0)
                        label_txt = f"#{global_id}:uninf {1-p_inf:.2f}"

                x, y, bw, bh = cell.bbox
                cv2.rectangle(annotated, (x, y), (x + bw, y + bh), box_color, 2)
                cv2.putText(annotated, label_txt, (x, max(14, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, box_color, 1, cv2.LINE_AA)

                all_rows.append(row)
                all_cells.append((cell, uf.name))

            field_views.append((uf.name, annotated, seg_mask, used_crop, len(cells), converted_bgr))

    if not all_rows:
        st.warning("No RBCs passed filtering across uploaded fields. Try lowering Min Cell Contrast or Pale Rim Sensitivity.")
        st.stop()

    df = pd.DataFrame(all_rows)

    # Top KPI summary bar (especially useful for Multi-Field Case Mode & Malaria)
    kcols = st.columns(4 if use_malaria else 2)
    kcols[0].metric("Fields Analyzed", len(field_views))
    kcols[1].metric("Total RBCs", len(df))
    if use_malaria:
        n_pos = int((df["malaria_status"] == "Suspected Parasite").sum())
        parasitemia = (n_pos / len(df)) * 100.0
        kcols[2].metric("Suspected Parasitized RBCs", n_pos)
        kcols[3].metric("Est. Parasitemia (%)", f"{parasitemia:.2f}%")

    # Suspected Parasites Verification Strip
    if use_malaria:
        pos_df = df[df["malaria_status"] == "Suspected Parasite"].sort_values("p_infected", ascending=False)
        st.subheader(f"Suspected Parasitized RBCs — Verify ({len(pos_df)} flagged)")
        if len(pos_df) == 0:
            st.success("No parasitized RBCs exceeded the suspicion threshold across the analyzed fields.")
        else:
            pcols = st.columns(6)
            for g_i, (_, r) in enumerate(pos_df.head(30).iterrows()):
                cell, fname = all_cells[int(r["global_id"])]
                with pcols[g_i % 6]:
                    st.image(
                        cv2.cvtColor(cell.malaria_crop_bgr, cv2.COLOR_BGR2RGB),
                        caption=f"#{int(r['global_id'])} ({fname}) | P={r['p_infected']*100:.1f}%\n{r['malaria_species']} ({r['species_conf']*100:.0f}%) | {r['malaria_stage']} ({r['stage_conf']*100:.0f}%)",
                        width="stretch",
                    )

    # Field viewer + Differential tables
    col1, col2 = st.columns([3, 2])
    with col1:
        selected_field = st.selectbox("Select field to inspect", [fv[0] for fv in field_views]) if len(field_views) > 1 else field_views[0][0]
        _, ann_img, mask_img, u_crop, n_c, conv_img = next(fv for fv in field_views if fv[0] == selected_field)
        st.subheader(f"Annotated Smear: {selected_field} ({n_c} RBCs | crop={u_crop}×{u_crop}px)")
        st.image(cv2.cvtColor(ann_img, cv2.COLOR_BGR2RGB), width="stretch")
        if conv_img is not None:
            ok, png_buf = cv2.imencode(".png", conv_img)
            if ok:
                st.download_button("Download Converted Chula-Style Image (.png)", data=png_buf.tobytes(), file_name=f"converted_{selected_field}.png", mime="image/png")
        if show_mask:
            st.image(mask_img, caption="Binary Segmentation Mask", width="stretch")

    with col2:
        if use_malaria:
            st.subheader("Malaria Species & Stage Summary")
            pos_only = df[df["malaria_status"] == "Suspected Parasite"]
            if len(pos_only) > 0:
                sp_sum = pos_only["malaria_species"].value_counts().rename_axis("species").reset_index(name="count")
                st_sum = pos_only["malaria_stage"].value_counts().rename_axis("stage").reset_index(name="count")
                st.dataframe(sp_sum, width="stretch", hide_index=True)
                st.dataframe(st_sum, width="stretch", hide_index=True)
            else:
                st.info("0 suspected parasites flagged.")

        if use_rbc:
            st.subheader("RBC Morphology Differential")
            summary = df["rbc_prediction"].value_counts().rename_axis("morphology").reset_index(name="count")
            summary["percent"] = (summary["count"] / len(df) * 100).round(2)
            st.dataframe(summary, width="stretch", hide_index=True)
            st.bar_chart(summary.set_index("morphology")["count"])

        st.download_button(
            "Download Full Case CSV Report",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="smearscope_case_report.csv",
            mime="text/csv",
        )

    if use_rbc:
        st.subheader("Inspect Cropped RBCs (Morphology)")
        opts = ["ALL"] + sorted(df["rbc_prediction"].unique().tolist())
        sel = st.selectbox("Filter crops by RBC class", opts)
        f_idx = df.index if sel == "ALL" else df[df["rbc_prediction"] == sel].index
        cols = st.columns(6)
        for grid_i, row_i in enumerate(list(f_idx)[:60]):
            c, fname = all_cells[int(df.loc[row_i, "global_id"])]
            r = df.loc[row_i]
            with cols[grid_i % 6]:
                st.image(
                    cv2.cvtColor(c.crop_bgr, cv2.COLOR_BGR2RGB),
                    caption=f"#{int(r['global_id'])} {r['rbc_prediction']} ({r['rbc_confidence']*100:.1f}%)",
                    width="stretch",
                )

else:
    crops, names = [], []
    for uf in uploaded_files:
        img = cv2.imdecode(np.asarray(bytearray(uf.read()), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            crops.append(img)
            names.append(uf.name)

    if crops:
        rows = [{"file": n} for n in names]
        x = preprocess_batch(crops, img_size=cfg.img_size)
        if use_rbc:
            probs = softmax_batch(rbc_sess.run(None, {rbc_inp: x})[0])
            for i, p in enumerate(probs):
                idx = int(np.argmax(p))
                rows[i]["rbc_prediction"] = rbc_classes[idx]
                rows[i]["rbc_confidence"] = round(float(p[idx]), 4)
        if use_malaria:
            sp_l, st_l = mal_sess.run(None, {mal_inp: x})
            spp_all, stp_all = softmax_batch(sp_l), softmax_batch(st_l)
            for i, (spp, stp) in enumerate(zip(spp_all, stp_all)):
                sp_i, st_i = int(np.argmax(spp)), int(np.argmax(stp))
                rows[i]["malaria_species"] = MALARIA_SPECIES[sp_i]
                rows[i]["species_conf"] = round(float(spp[sp_i]), 4)
                rows[i]["malaria_stage"] = MALARIA_STAGES[st_i]
                rows[i]["stage_conf"] = round(float(stp[st_i]), 4)
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
