//! Tests of the Train tab's grid, legend and form defaults ([`super`]).

use super::super::tests::mac;
use super::*;

#[test]
fn family_rows_pad_to_the_widest_family() {
    let cap = mac();
    let (rows, cols) = family_rows(&cap);
    assert_eq!(rows.len(), cap.families.len());
    assert_eq!(
        cols,
        cap.families.iter().map(|f| f.sizes.len()).max().unwrap()
    );
    for (row, f) in rows.iter().zip(&cap.families) {
        assert_eq!(row.title, f.title);
        assert_eq!(row.sizes.len() + row.pad, cols);
        assert_eq!(row.default_lr, recipe::default_lr_label(f.family));
        let r = recipe::recommended(f.family);
        assert_eq!(
            row.recommended,
            format!(
                "{} ep \u{b7} patience {} \u{b7} lr {}",
                r.epochs, r.patience, row.default_lr
            )
        );
        for (cell, z) in row.sizes.iter().zip(&f.sizes) {
            assert_eq!(cell.label, f.family.base_name(z.size));
            assert_eq!(cell.weight, latency_parts(z.latency).0);
            // An estimate is shown with its short form, or neither.
            assert_eq!(cell.estimate.is_empty(), cell.short.is_empty());
        }
    }
}

#[test]
fn notices_and_latencies_are_listed_once_in_order() {
    let cap = mac();
    let notices = notice_rows(&cap);
    let mut seen = Vec::new();
    for n in &notices {
        assert!(!seen.contains(&n.notice), "{}", n.notice);
        seen.push(n.notice);
    }
    for f in cap.families.iter().filter(|f| f.available) {
        let row = notices
            .iter()
            .find(|n| n.notice == f.family.notice())
            .unwrap();
        assert!(row.families.split(", ").any(|t| t == f.title));
    }
    let weights: Vec<&str> = latency_rows(&cap).iter().map(|l| l.weight).collect();
    let rank = |w: &str| match w {
        "light" => 0,
        "medium" => 1,
        _ => 2,
    };
    assert!(
        weights.windows(2).all(|w| rank(w[0]) < rank(w[1])),
        "{weights:?}"
    );
}

#[test]
fn form_defaults_show_blank_for_unset() {
    assert_eq!(blank_or::<u32>(None), "");
    assert_eq!(blank_or(Some(0.0005_f32)), "0.0005");
    let choices = lr_schedule_choices(None);
    assert_eq!(choices[0].value, "");
    assert_eq!(choices.iter().filter(|c| c.selected).count(), 1);
    assert!(choices[0].selected);
    let s = recipe::LrSchedule::ALL[0];
    let choices = lr_schedule_choices(Some(s));
    let picked: Vec<&str> = choices
        .iter()
        .filter(|c| c.selected)
        .map(|c| c.value)
        .collect();
    assert_eq!(picked, [s.as_str()]);
    let (metrics, hint) = select_choices(&Default::default());
    assert_eq!(metrics.iter().filter(|m| m.selected).count(), 1);
    assert_eq!(metrics.iter().find(|m| m.selected).unwrap().hint, hint);
    let scenes = scene_choices();
    assert_eq!(scenes.len(), SCENE_CHOICES.len());
    assert_eq!(scenes[0].value, "all");
}
