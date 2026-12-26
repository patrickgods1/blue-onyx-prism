//! Tests of the class catalog ([`super`]): spellings of one class, the filters of the enabled
//! models, and the order.

use super::*;

#[test]
fn alias_spellings_are_one_class() {
    let voc = ModelClasses {
        name: "voc".into(),
        enabled: true,
        classes: s(&["motorbike", "pottedplant", "person"]),
        object_filter: None,
        error: None,
    };
    let review = s(&["person", "motorcycle", "raccoon"]);
    assert_eq!(
        relevant_classes(&review, &[], std::slice::from_ref(&voc)),
        ["person", "motorcycle"]
    );
    let cat = class_catalog(&review, &[], &BTreeMap::new(), &[voc]);
    let moto: Vec<_> = cat
        .iter()
        .filter(|e| coco_class(&e.name) == Some("motorcycle"))
        .collect();
    assert_eq!(moto.len(), 1);
    assert_eq!(
        (moto[0].name.as_str(), moto[0].models.as_slice()),
        ("motorcycle", &["voc".to_string()][..])
    );
    assert_eq!(
        cat.iter()
            .filter(|e| coco_class(&e.name) == Some("potted plant"))
            .count(),
        1
    );
}

fn s(v: &[&str]) -> Vec<String> {
    v.iter().map(|x| (*x).to_string()).collect()
}

fn model(name: &str, enabled: bool, classes: &[&str], filter: Option<&[&str]>) -> ModelClasses {
    ModelClasses {
        name: name.into(),
        enabled,
        classes: s(classes),
        object_filter: filter.map(s),
        error: None,
    }
}

#[test]
fn relevant_classes_follow_the_enabled_models_filters() {
    let review = s(&["Person", "car", "dog", "raccoon", "bird"]);
    let general = model("general", true, &["person", "vehicle", "dog"], None);
    let coco = model(
        "coco",
        true,
        &["person", "car", "dog", "bird"],
        Some(&["car"]),
    );
    let off = model("off", false, &["raccoon"], None);
    // Global filter empty: general = all its classes; coco = car only; off ignored.
    assert_eq!(
        relevant_classes(&review, &[], &[general.clone(), coco.clone(), off.clone()]),
        ["Person", "car", "dog"],
        "review order and spelling"
    );
    // Global filter applies to general only; a name the model lacks never matches.
    assert_eq!(
        relevant_classes(&review, &s(&["PERSON", "bird"]), &[general.clone(), coco]),
        ["Person", "car"]
    );
    // An empty own filter = every class, even with a global filter.
    let all = model("all", true, &["bird"], Some(&[]));
    assert_eq!(relevant_classes(&review, &s(&["person"]), &[all]), ["bird"]);
    // Unreadable class names: the filter as is; without a filter nothing.
    let mut broken = model("broken", true, &[], Some(&["raccoon"]));
    broken.error = Some("x".into());
    assert_eq!(
        relevant_classes(&review, &[], &[broken.clone()]),
        ["raccoon"]
    );
    broken.object_filter = None;
    assert!(relevant_classes(&review, &[], &[broken]).is_empty());
    assert!(relevant_classes(&review, &[], &[off]).is_empty());
}

#[test]
fn the_catalog_lists_review_classes_first_then_by_category() {
    let review = s(&["raccoon", "Person", "package"]);
    let hidden = s(&["package"]);
    let over: BTreeMap<String, Vec<String>> =
        [("package".to_string(), s(&["package", "parcel"]))].into();
    let models = [
        model("general", true, &["person", "vehicle", "Dog"], None),
        model("coco", false, &["person", "car"], None),
    ];
    let e = class_catalog(&review, &hidden, &over, &models);
    let names: Vec<&str> = e.iter().map(|x| x.name.as_str()).collect();
    assert_eq!(&names[..3], ["raccoon", "Person", "package"]);
    // Once each, case-insensitively.
    let lower: BTreeSet<String> = names.iter().map(|n| n.to_lowercase()).collect();
    assert_eq!(lower.len(), names.len());
    assert!(!names.contains(&"person"));
    assert!(
        names.contains(&"dog") && !names.contains(&"Dog"),
        "first spelling wins"
    );
    // The rest: vehicles, then animals, then objects, alphabetical within.
    let rest = &e[3..];
    let ranks: Vec<u8> = rest.iter().map(|x| category_rank(x.category)).collect();
    assert!(ranks.windows(2).all(|w| w[0] <= w[1]), "{ranks:?}");
    assert_eq!(rest[0].category, Category::Vehicle);
    assert_eq!(rest[0].name, "airplane");
    let objects: Vec<&str> = rest
        .iter()
        .filter(|x| x.category == Category::Object)
        .map(|x| x.name.as_str())
        .collect();
    assert_eq!(objects[0], "apple");
    assert!(objects.contains(&"vehicle") && objects.contains(&"toothbrush"));
    let by = |n: &str| e.iter().find(|x| x.name == n).unwrap();
    let p = by("package");
    assert!(p.in_list && p.hidden && !p.coco);
    assert_eq!(p.phrases, ["package", "parcel"]);
    assert_eq!(p.category, Category::Object);
    let person = by("Person");
    assert!(person.in_list && !person.hidden && person.coco);
    assert_eq!(person.models, ["general", "coco"]);
    assert_eq!(person.phrases, ["person", "pedestrian"]);
    let r = by("raccoon");
    assert!(!r.coco && r.models.is_empty());
    assert_eq!(r.category, Category::Animal);
    let car = by("car");
    assert!(!car.in_list && car.coco);
    assert_eq!(car.phrases, ["car", "van", "pickup truck"]);
    assert_eq!(car.models, ["coco"]);
    assert_eq!(by("vehicle").models, ["general"]);
    assert_eq!(by("hair drier").phrases, ["hair drier"]);
}

#[test]
fn the_catalog_of_a_config_reads_model_classes() {
    let dir = std::env::temp_dir().join(format!("bop-catalog-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("m.onnx"), b"x").unwrap();
    std::fs::write(dir.join("m.yaml"), "names: [person, raccoon]\n").unwrap();
    let mut c = Config {
        download_dir: Some(dir.clone()),
        ..Config::default()
    };
    c.models = vec![
        crate::config::ModelConfig {
            name: Some("m".into()),
            path: dir.join("m.onnx"),
            ..crate::config::ModelConfig::default()
        },
        crate::config::ModelConfig {
            name: Some("gone".into()),
            path: dir.join("gone.onnx"),
            ..crate::config::ModelConfig::default()
        },
        crate::config::ModelConfig {
            name: Some("badclasses".into()),
            path: dir.join("m.onnx"),
            classes: Some(dir.join("nope.yaml")),
            ..crate::config::ModelConfig::default()
        },
    ];
    c.collect.hidden_classes = vec!["bird".into()];
    let cat = ClassCatalog::for_config(&c);
    assert_eq!(cat.models[0].classes, ["person", "raccoon"]);
    assert_eq!(cat.models[0].error, None);
    assert!(
        cat.models[1]
            .error
            .as_deref()
            .unwrap()
            .contains("not there yet")
    );
    assert!(cat.models[2].error.is_some() && cat.models[2].classes.is_empty());
    assert_eq!(cat.relevant, ["person", "raccoon"]);
    assert_eq!(cat.hidden, ["bird"]);
    assert_eq!(cat.classes, c.collect.classes);
    let v = serde_json::to_value(&cat).unwrap();
    for k in [
        "classes",
        "hidden",
        "relevant",
        "global_object_filter",
        "models",
        "entries",
    ] {
        assert!(v.get(k).is_some(), "{k}");
    }
    assert_eq!(v["models"][0]["object_filter"], serde_json::Value::Null);
    assert_eq!(v["models"][0]["error"], serde_json::Value::Null);
    let e = &v["entries"][0];
    assert_eq!(e["name"], "person");
    assert_eq!(e["category"], "person");
    for k in ["in_list", "hidden", "coco", "models", "phrases"] {
        assert!(e.get(k).is_some(), "{k}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
