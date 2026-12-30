//! Tests of the exact folder names ([`super`]): a training run's staging, a review export's scratch.

use super::super::tests::hex;
use super::*;

#[test]
fn staging_names() {
    assert!(is_staging_name(".m.train-staging"));
    assert!(!is_staging_name(".train-staging"));
    assert!(!is_staging_name("m.train-staging"));
    assert!(!is_staging_name(".m.train-staging.busy"));
}

#[test]
fn building_names_are_matched_exactly() {
    let id = hex(0xabc_def);
    assert!(is_building_name(&format!(".building-{id}")));
    assert!(is_building_name(&format!(".20261123-1200.building-{id}")));
    assert!(is_building_name(&format!(".export-20261123.building-{id}")));
    assert!(!is_building_name(&format!("x.building-{id}")));
    assert!(!is_building_name(&format!("..building-{id}")));
    assert!(!is_building_name(&format!(".building-{}", &id[1..])));
    assert!(!is_building_name(&format!(".building-{id}0")));
    assert!(!is_building_name(&format!(
        ".building-{}",
        id.to_uppercase()
    )));
    assert!(!is_building_name(&format!(".building-{id}.busy")));
    assert!(!is_building_name("building"));
}
