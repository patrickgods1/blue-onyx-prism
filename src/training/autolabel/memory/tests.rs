//! Tests of the labelers' memory rules ([`super`]): what each takes on the card and as commit, the
//! options a card cannot hold, and that the script and the Auto-label tab carry the same numbers.

use super::super::FrameFilter;
use super::*;

fn request() -> AutolabelRequest {
    AutolabelRequest::new(FrameFilter::default())
}

fn mb(key: &str) -> u64 {
    res_catalog::autolabel_weights(key)
        .unwrap()
        .size()
        .div_ceil(MIB)
}

/// QA-072: the script's limit, read from the script itself.
#[test]
fn the_siglip_cpu_limit_is_the_scripts() {
    let script = include_str!("../../../../scripts/autolabel.py");
    let value = script
        .lines()
        .find_map(|l| l.strip_prefix("SIGLIP_CPU_MAX_ANIMALS = "))
        .expect("SIGLIP_CPU_MAX_ANIMALS in scripts/autolabel.py");
    assert_eq!(
        value.trim().parse::<usize>().unwrap(),
        SIGLIP_CPU_MAX_ANIMALS
    );
}

/// QA-072: SigLIP 2 goes on the GPU, at its whole checkpoint, with more animal classes than
/// the script ranks on the CPU; with fewer it does not, and under two it is not loaded.
#[test]
fn siglip_is_on_the_gpu_with_many_animal_classes() {
    let animals = |n: usize| -> Vec<String> {
        let mut v = vec!["person".to_string(), "car".into()];
        v.extend(
            [
                "dog", "cat", "raccoon", "deer", "fox", "coyote", "bear", "rabbit", "squirrel",
                "opossum", "skunk", "bird", "horse", "cow",
            ]
            .into_iter()
            .take(n)
            .map(String::from),
        );
        assert_eq!(animal_count(&v), n, "{v:?}");
        v
    };
    let siglip = |classes: &[String], r: &AutolabelRequest| {
        labelers_on_gpu(r, classes)
            .into_iter()
            .find(|l| l.name == "SigLIP 2")
    };
    let r = request();
    assert!(r.siglip);
    let on = siglip(&animals(SIGLIP_CPU_MAX_ANIMALS + 1), &r).expect("13 animal classes");
    assert_eq!(on.weights_mb, mb("siglip2-base"));
    assert!(siglip(&animals(SIGLIP_CPU_MAX_ANIMALS), &r).is_none());
    assert!(siglip(&animals(1), &r).is_none());
    let mut off = r.clone();
    off.siglip = false;
    assert!(siglip(&animals(SIGLIP_CPU_MAX_ANIMALS + 1), &off).is_none());
    // The warning counts it.
    let many = animals(SIGLIP_CPU_MAX_ANIMALS + 1);
    let with = job_need(&r, &many).unwrap();
    let without = job_need(&r, &animals(2)).unwrap();
    assert!(with.need_mb > without.need_mb);
    assert!(with.detail.contains("SigLIP 2"), "{}", with.detail);
}

#[test]
fn the_default_run_puts_three_labelers_on_the_gpu() {
    let names: Vec<String> = labelers_on_gpu(&request(), &[])
        .into_iter()
        .map(|l| l.name)
        .collect();
    assert_eq!(
        names,
        ["MM-Grounding-DINO tiny", "RF-DETR L", "Qwen3-VL 2B"]
    );
    let mut sam = request();
    sam.gdino = None;
    sam.sam3 = true;
    assert_eq!(labelers_on_gpu(&sam, &[])[0].name, "SAM 3");
    let mut model = request();
    model.with_model = Some("IPcam-general".into());
    assert!(labelers_on_gpu(&model, &[]).is_empty());
    assert_eq!(job_need(&model, &[]), None);
    let need = job_need(&request(), &[]).unwrap();
    let weights: u64 = labelers_on_gpu(&request(), &[])
        .iter()
        .map(|l| l.weights_mb)
        .sum();
    assert_eq!(
        need.need_mb,
        weights + weights * WORKING_PERCENT / 100 + CONTEXT_MB
    );
    assert!(need.detail.contains("Qwen3-VL 2B"), "{}", need.detail);
}

#[test]
fn options_a_card_cannot_hold_are_refused_with_what_fits() {
    let mut r = request();
    // Unknown memory: nothing refused.
    r.vlm = Some(VlmSize::Qwen8b);
    assert_eq!(too_big(&r, &[], 0, "GPU"), None);
    // Qwen3-VL 8B (17.5 GB) on an 8 GB card.
    let e = too_big(&r, &[], 8192, "NVIDIA GeForce GTX 1070 Ti (cuda:0)").unwrap();
    assert!(e.starts_with("Qwen3-VL 8B needs at least "), "{e}");
    assert!(
        e.contains("NVIDIA GeForce GTX 1070 Ti (cuda:0) has 8.0 GB"),
        "{e}"
    );
    assert!(
        e.contains("choose Qwen3-VL 2B or turn the VLM check off"),
        "{e}"
    );
    // 4B (8.9 GB) does not fit 8 GB either; it does fit 12 GB, where 8B does not.
    r.vlm = Some(VlmSize::Qwen4b);
    assert!(too_big(&r, &[], 8192, "g").is_some());
    assert_eq!(too_big(&r, &[], 12288, "g"), None);
    r.vlm = Some(VlmSize::Qwen8b);
    assert!(
        too_big(&r, &[], 12288, "g")
            .unwrap()
            .contains("choose Qwen3-VL 4B")
    );
    assert_eq!(too_big(&r, &[], 24576, "g"), None);
    // The default run fits an 8 GB card; on a 4 GB one 2B does not and nothing smaller exists.
    let d = request();
    assert_eq!(too_big(&d, &[], 8192, "g"), None);
    let small = too_big(&d, &[], 4096, "g").unwrap();
    assert!(small.contains("Qwen3-VL 2B needs"), "{small}");
    assert!(
        small.contains("For the VLM check turn the VLM check off"),
        "{small}"
    );
}

#[test]
fn form_values_carry_the_catalog_sizes() {
    assert_eq!(
        form_option_need_mb("2b"),
        Some(mb("qwen3-vl-2b") + CONTEXT_MB)
    );
    assert_eq!(
        form_option_need_mb("8b"),
        Some(mb("qwen3-vl-8b") + CONTEXT_MB)
    );
    assert_eq!(
        form_option_need_mb("tiny"),
        Some(mb("mm-gdino-tiny") + CONTEXT_MB)
    );
    assert!(form_option_need_mb("sam3").unwrap() > 3000);
    assert_eq!(form_option_need_mb("off"), None);
}

/// The Auto-label tab's options carry the needs this module refuses by, so the page disables
/// exactly what a request would be refused for.
#[test]
fn the_page_options_carry_the_same_needs() {
    let html = include_str!("../../../../templates/train/autolabel.html");
    for value in ["tiny", "base", "large", "sam3", "2b", "4b", "8b"] {
        let need = form_option_need_mb(value).unwrap();
        let want = format!("value=\"{value}\" data-need-mb=\"{need}\"");
        assert!(html.contains(&want), "{want} missing from autolabel.html");
    }
}

#[test]
fn embeddings_need_the_vision_tower_only() {
    let pascal = embed_need(Some(6));
    assert_eq!(
        pascal.need_mb,
        SIGLIP_VISION_MB + EMBED_BATCH_MB + CONTEXT_MB
    );
    assert_eq!(embed_need(None).need_mb, pascal.need_mb);
    let turing = embed_need(Some(7));
    assert_eq!(
        turing.need_mb,
        SIGLIP_VISION_MB / 2 + EMBED_BATCH_MB + CONTEXT_MB
    );
    assert!(turing.smaller.contains("dhash"), "{}", turing.smaller);
}

#[test]
fn apple_silicon_gets_no_free_memory_warning() {
    let mps = Accelerator::Mps {
        name: "Apple M1".into(),
        memory_mb: 1,
    };
    assert_eq!(gpu_warning(&request(), &[], &mps), None);
}

const GIB: u64 = 1 << 30;

fn classes(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| (*s).to_string()).collect()
}

/// A request with only the given labelers.
fn only(
    sam3: bool,
    gdino: Option<GdinoSize>,
    vlm: Option<VlmSize>,
    siglip: bool,
) -> AutolabelRequest {
    let mut r = request();
    r.sam3 = sam3;
    r.gdino = gdino;
    r.vlm = vlm;
    r.siglip = siglip;
    r
}

#[test]
fn commit_needs_add_up_the_labelers_a_run_loads() {
    let animals = classes(&["person", "car", "dog", "cat"]);
    // RF-DETR L + SigLIP 2: the measured 4.6 GB.
    let rf_siglip = commit_need(&only(false, None, None, true), &animals).unwrap();
    assert_eq!(
        rf_siglip.bytes,
        LABELERS_BASE_COMMIT_BYTES + SIGLIP_COMMIT_BYTES
    );
    assert_eq!(rf_siglip.bytes, EMBED_COMMIT_BYTES);
    assert_eq!(
        rf_siglip.detail,
        "PyTorch and RF-DETR L 2.6 GB + SigLIP 2 2.0 GB"
    );
    assert_eq!(
        rf_siglip.lighter.as_deref(),
        Some("turn off SigLIP 2 (or label with a trained model, --with-model)")
    );
    // SigLIP 2 is not loaded with fewer than two animal classes: RF-DETR L alone.
    let one_animal = commit_need(&only(false, None, None, true), &classes(&["person", "dog"]));
    assert_eq!(one_animal.unwrap().bytes, LABELERS_BASE_COMMIT_BYTES);
    let rf = commit_need(&only(false, None, None, false), &animals).unwrap();
    assert_eq!((rf.bytes, rf.lighter), (LABELERS_BASE_COMMIT_BYTES, None));
    // SAM 3: twice its 3.2 GB checkpoint, above its 5.0 GB floor.
    let sam = commit_need(&only(true, None, None, false), &animals).unwrap();
    let sam3 = crate::resources::hf_token::sam3_resource().unwrap().size();
    assert_eq!(sam.bytes, LABELERS_BASE_COMMIT_BYTES + 2 * sam3);
    assert!(2 * sam3 > SAM3_COMMIT_FLOOR_BYTES);
    assert!(sam.detail.ends_with(" + SAM 3 6.4 GB"), "{}", sam.detail);
    // The default run: MM-Grounding-DINO tiny, RF-DETR L, Qwen3-VL 2B, SigLIP 2, about 13.8 GB.
    let d = commit_need(&request(), &animals).unwrap();
    assert_eq!(
        d.bytes,
        LABELERS_BASE_COMMIT_BYTES
            + 2 * mb_bytes("mm-gdino-tiny")
            + 2 * mb_bytes("qwen3-vl-2b")
            + SIGLIP_COMMIT_BYTES
    );
    assert!((13 * GIB..14 * GIB).contains(&d.bytes), "{}", d.detail);
    assert_eq!(
        d.lighter.as_deref(),
        Some(
            "turn off Qwen3-VL 2B or SigLIP 2 or MM-Grounding-DINO tiny (or label with a \
                 trained model, --with-model)"
        )
    );
    // The run that filled C:: SAM 3, RF-DETR L, Qwen3-VL 2B, SigLIP 2, about 19 GB.
    let full = commit_need(&only(true, None, Some(VlmSize::Qwen2b), true), &animals).unwrap();
    assert!(
        (18 * GIB..20 * GIB).contains(&full.bytes),
        "{}",
        full.detail
    );
    // A run with a model labels in this process.
    let mut model = request();
    model.with_model = Some("IPcam-general".into());
    assert_eq!(commit_need(&model, &animals), None);
}

fn mb_bytes(key: &str) -> u64 {
    res_catalog::autolabel_weights(key).unwrap().size()
}

/// The decision on the dev box (commit 23.65 GB limit, ~5.05 GB free, `c:\pagefile.sys 2935
/// 24576`, 15.2 GB free on C:, so no growth under the 16 GB margin) for each labeler set.
#[test]
fn this_box_runs_rfdetr_alone_and_refuses_the_rest() {
    use crate::training::commit::{refusal, tests::this_box};
    let animals = classes(&["person", "car", "dog", "cat"]);
    let h = this_box();
    let refused = |r: &AutolabelRequest| refusal(&commit_need(r, &animals).unwrap(), Some(&h));
    // RF-DETR L alone: 2.6 + 1 spare fits 5.05.
    assert_eq!(refused(&only(false, None, None, false)), None);
    // RF-DETR L + SigLIP 2: 4.6 + 1 does not (that run grew the paging file by 2 GB from here).
    let e = refused(&only(false, None, None, true)).unwrap();
    assert!(
        e.starts_with("this auto-label run needs about 5.6 GB"),
        "{e}"
    );
    // Every SAM 3 run.
    for r in [
        only(true, None, None, false),
        only(true, None, Some(VlmSize::Qwen2b), true),
    ] {
        let e = refused(&r).unwrap();
        assert!(e.contains("SAM 3"), "{e}");
        assert!(
            e.contains("the paging file on C: can grow only while 16 GB"),
            "{e}"
        );
    }
    // The example in docs/training/train.md "Memory commit check before a job".
    assert_eq!(
        refused(&only(true, None, None, false)).unwrap(),
        "this auto-label run needs about 10.0 GB of memory commit (PyTorch and RF-DETR L 2.6 \
             GB + SAM 3 6.4 GB, 1.0 GB kept spare); 5.0 GB is free and the paging file on C: can \
             grow only while 16 GB stays free there (15.2 GB free now). Free space on C:, put the \
             paging file on another drive, or turn off SAM 3 (or label with a trained model, \
             --with-model), then start the job again."
    );
    // The default run.
    assert!(refused(&request()).is_some());
}
