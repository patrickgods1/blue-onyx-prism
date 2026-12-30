//! Tests of the style sheet's rules, with the small CSS readers they use ([`css_rules`],
//! [`css_selectors`]).

use crate::server::pages::static_file;

/// The phone drawer: style.css hides the rail and shows the Menu button under one media query,
/// and shell.js closes an open drawer when the window leaves it; both name the same query.
#[test]
fn the_drawer_and_the_rail_switch_at_one_query() {
    let js = static_file("shell.js").unwrap();
    let q = js.split("var NARROW = \"").nth(1).unwrap();
    let q = &q[..q.find('"').unwrap()];
    let css = static_file("style.css").unwrap();
    let at = format!("@media {q}");
    let rules = css_selectors(css);
    for sel in [".rail-slot", ".rail-menu"] {
        assert!(
            rules
                .iter()
                .any(|(within, s)| s == sel && within == std::slice::from_ref(&at)),
            "{sel} under {at}"
        );
    }
}

/// The keyboard focus ring: buttons, links, summaries and fields share the one rule that
/// draws it, and no other rule was pasted into that selector list (a `::placeholder` rule
/// once was, which took the ring off buttons, links and summaries).
#[test]
fn the_focus_ring_rule_keeps_its_whole_selector_list() {
    let css = static_file("style.css").unwrap();
    let rules = css_selectors(css);
    let (within, list) = rules
        .iter()
        .find(|(_, s)| s.split(", ").any(|p| p == "button:focus-visible"))
        .expect("the focus ring rule");
    assert!(within.is_empty(), "{within:?}");
    let parts: Vec<&str> = list.split(", ").collect();
    for want in [
        "button:focus-visible",
        "a:focus-visible",
        "summary:focus-visible",
        "input:focus-visible",
        "select:focus-visible",
        "textarea:focus-visible",
    ] {
        assert!(parts.contains(&want), "{want} in {list}");
    }
    assert!(
        parts.iter().all(|p| p.ends_with(":focus-visible")),
        "{list}"
    );
    let at = css.find("button:focus-visible,").unwrap();
    let body = &css[at..];
    let body = &body[body.find('{').unwrap()..body.find('}').unwrap()];
    assert!(body.contains("outline: 2px solid var(--accent)"), "{body}");
    // Example text has its own rule.
    assert!(
        rules
            .iter()
            .filter(|(_, s)| s.contains("::placeholder"))
            .all(|(_, s)| s == "::placeholder"),
        "::placeholder joined to another selector"
    );
}

/// The Models tab's table (`table.tr-results`): a fixed table from a 40rem card, one card per
/// run below that, chosen by the card's width (a container query on its box), never a table
/// that scrolls sideways. The set columns leave the Model column at least 6.5rem.
#[test]
fn the_models_table_is_cards_below_the_width_its_columns_need() {
    let css = static_file("style.css").unwrap();
    let rules = css_selectors(css);
    let wide = ["@container tr-results (width >= 40rem)".to_string()];
    let narrow = ["@container tr-results (width < 40rem)".to_string()];
    assert!(css.contains(
        ".scroll:has(> table.tr-results) { container: tr-results / inline-size; overflow-x: \
             visible; }"
    ));
    let under = |within: &[String], sel: &str| rules.iter().any(|(w, s)| w == within && s == sel);
    assert!(under(&wide, "table.tr-results"), "the fixed table");
    assert!(under(&narrow, "table.tr-results"), "the cards");
    assert!(under(
        &narrow,
        "table.tr-results > tbody > tr > td[data-label]::before"
    ));
    // The set columns, three figures, Speed and the buttons, leave Model 6.5rem of 40.
    let width = |sel: &str| -> f64 {
        let at = css
            .find(&format!("{sel} {{ width: "))
            .unwrap_or_else(|| panic!("{sel}"));
        let rest = &css[at + sel.len() + " { width: ".len()..];
        rest[..rest.find("rem").unwrap()].parse().unwrap()
    };
    let set = 3.0 * width("table.tr-results th.tr-c-num")
        + width("table.tr-results th.tr-c-speed")
        + width("table.tr-results th.tr-c-use");
    assert!(set + 6.5 <= 40.0, "{set}rem of set columns");
    // Nothing of it sticks to an edge: it never scrolls.
    let models = &css[css.find("/* The Models tab. Six columns").unwrap()..];
    let models = &models[..models.find("table.tr-results tr[id^=").unwrap()];
    assert!(!models.contains("sticky"), "{models}");
}

/// The declarations of each rule of `css` as (property, value), comments left out. Nested
/// blocks (`@media`) give their inner rules; a rule is what follows the last `{` before a `}`.
fn css_rules(css: &str) -> Vec<Vec<(String, String)>> {
    let mut text = String::with_capacity(css.len());
    let mut rest = css;
    while let Some(start) = rest.find("/*") {
        text.push_str(&rest[..start]);
        rest = rest[start..]
            .find("*/")
            .map_or("", |end| &rest[start + end + 2..]);
    }
    text.push_str(rest);
    text.split('}')
        .filter_map(|chunk| chunk.rsplit_once('{').map(|(_, body)| body))
        .map(|body| {
            body.split(';')
                .filter_map(|d| d.split_once(':'))
                .map(|(p, v)| (p.trim().to_ascii_lowercase(), v.trim().to_string()))
                .collect()
        })
        .collect()
}

/// Each style rule's selector in `css` with the at-rule preludes around it (outermost
/// first), comments and quoted strings skipped.
fn css_selectors(css: &str) -> Vec<(Vec<String>, String)> {
    let (mut out, mut stack, mut prelude) = (Vec::new(), Vec::<String>::new(), String::new());
    let mut chars = css.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '/' if chars.peek() == Some(&'*') => {
                chars.next();
                let mut last = ' ';
                for d in chars.by_ref() {
                    if last == '*' && d == '/' {
                        break;
                    }
                    last = d;
                }
            }
            '"' | '\'' => {
                prelude.push(c);
                for d in chars.by_ref() {
                    prelude.push(d);
                    if d == c {
                        break;
                    }
                }
            }
            '{' => {
                let p = prelude.split_whitespace().collect::<Vec<_>>().join(" ");
                if !p.starts_with('@') {
                    out.push((stack.clone(), p.clone()));
                }
                stack.push(p);
                prelude.clear();
            }
            '}' => {
                stack.pop();
                prelude.clear();
            }
            ';' => prelude.clear(),
            _ => prelude.push(c),
        }
    }
    out
}

#[test]
fn css_selectors_know_their_media_blocks() {
    let got = css_selectors(
        "a:hover { x: \"}\" } /* b:hover { } */\n@media (hover: hover) { b:hover { y: 1; } }\nc { }",
    );
    assert_eq!(got.len(), 3, "{got:?}");
    assert_eq!(got[0], (vec![], "a:hover".to_string()));
    assert_eq!(got[1].0, vec!["@media (hover: hover)".to_string()]);
    assert_eq!(got[2], (vec![], "c".to_string()));
}

/// The shell's small fixes: a finger gets a 44 px hit box on the term chips, the table heads'
/// sort buttons (not beside a "?", whose box would overlap) and the brand links; Review's
/// narrow rail puts a badge right of its icon and fits a short window; a card that starts with
/// an h3 opens without a blank band.
#[test]
fn shell_hit_boxes_narrow_rail_and_card_heads() {
    let css = static_file("style.css").unwrap();
    let rules = css_selectors(css);
    let within = |media: &str, sel: &str| {
        rules.iter().any(|(w, s)| {
            w.iter().any(|m| m.contains(media)) && s.split(',').any(|x| x.trim() == sel)
        })
    };
    for sel in [
        "button.term.chip::before",
        "th:not(:has(.term-q)) .th-sort::before",
        ".topbar .brand::before",
        ".rail .brand::before",
    ] {
        assert!(within("pointer: coarse", sel), "{sel}");
    }
    assert!(
        !rules
            .iter()
            .any(|(_, s)| s.split(',').any(|x| x.trim() == "th .th-sort::before")),
        "a sort button beside a ? gets no hit box"
    );
    // Room for "132" or "9.5k" (cut to "1…" once): from just past the icon's middle out to
    // the rail's own right padding, 3 px sides.
    assert!(css.contains(
        ".shell[data-page=\"review\"] .rail-slot .rail-badge { position: absolute; top: -2px; \
             left: calc(50% + 0.5rem); max-width: calc(50% - 0.5rem + var(--sp-1));"
    ));
    assert!(css.contains(".rail-slot .rail { padding-left: max(var(--sp-1), env(safe-area-inset-left)); padding-right: var(--sp-1); }"));
    assert!(css.contains(
        ".shell[data-page=\"review\"] .rail-slot .theme-switch legend { position: absolute; \
             width: 1px; height: 1px;"
    ));
    assert!(within(
        "pointer: fine",
        ".shell[data-page=\"review\"] .rail-slot nav a"
    ));
    assert!(
        rules
            .iter()
            .any(|(w, s)| w.is_empty() && s.starts_with(".card > :is(h2, h3):nth-child(1 of "))
    );
}

/// Nothing inside a sideways scroller widens the page: `.scroll` is the containing block of a
/// header's absolute `.sr-only` text (it landed past the window's edge and scrolled the whole
/// Config page), and the Config Models table turns into cards by its box's width (container
/// `mc`), never by the window's, so it never needs a sideways scroll of its own.
#[test]
fn scrollers_hold_what_is_inside_them() {
    let css = static_file("style.css").unwrap();
    let rules = css_selectors(css);
    let body = |sel: &str| {
        let i = css
            .find(&format!("\n{sel} {{"))
            .unwrap_or_else(|| panic!("{sel}"));
        let rest = &css[i..];
        rest[..rest.find('}').unwrap()].to_string()
    };
    assert!(body(".scroll").contains("position: relative"));
    assert!(body(".scroll:has(> table.model-card)").contains("container: mc / inline-size"));
    let cards: Vec<&Vec<String>> = rules
        .iter()
        .filter(|(_, sel)| sel == "table.model-card > thead")
        .map(|(within, _)| within)
        .collect();
    assert!(
        cards
            .iter()
            .any(|w| w.iter().any(|p| p.starts_with("@container mc (width <"))),
        "{cards:?}"
    );
    assert!(
        !cards
            .iter()
            .any(|w| w.iter().any(|p| p.contains("max-width: 900px"))),
        "the window no longer decides: {cards:?}"
    );
    // An in-place row menu's items are as wide as their words: a narrow last column once
    // squeezed them to one letter per line.
    assert!(body("details.row-menu.in-place .row-menu-items").contains("min-width: max-content"));
    assert!(!css.contains(".row-menu-items { min-width: 0; }"));
    assert!(css.contains("table.model-card > tbody > tr > td:empty { display: none; }"));
    // Home's Models and Stats: cards while their box is narrower than the table needs, the
    // phones' Sort by with them; the device wraps instead of being cut.
    assert!(body(".cq-cards").contains("container: cq-cards / inline-size"));
    assert!(body(".cq-cards.cq-wide").contains("container-name: cq-cards-wide"));
    for name in ["cq-cards", "cq-cards-wide"] {
        let within = |sel: &str| {
            rules.iter().any(|(w, s)| {
                s == sel
                    && w.iter()
                        .any(|p| p.starts_with(&format!("@container {name} (width <")))
            })
        };
        for sel in [
            "table.rcards > thead",
            ".sort-tools .sort-by",
            ".scroll:has(> table.rcards)",
            "table.stats.rcards td:first-child",
        ] {
            assert!(within(sel), "{name}: {sel}");
        }
    }
    let home = include_str!("../../../../templates/welcome.html");
    let stats = include_str!("../../../../templates/stats.html");
    assert!(home.contains(
        "<div class=\"cq-cards\"><div class=\"scroll\">\n<table class=\"models rcards\""
    ));
    assert!(stats.contains("<div class=\"cq-cards cq-wide\"><div class=\"scroll\""));
    assert!(css.contains("table.models td.dev, table.stats td.dev { white-space: normal;"));
    assert!(!css.contains("td.trunc"));
    assert!(!home.contains("class=\"trunc\"") && !stats.contains("class=\"trunc\""));
}

/// Phones and tablets: a tap leaves `:hover` set (iOS until the next tap elsewhere), so a
/// hover fill such as `button.danger:hover` stayed red after a tap and a cancelled confirm.
/// Every `:hover` rule is inside an `@media` whose condition has `hover: hover`; the
/// `:focus-visible` and `[aria-expanded]` twins that shared a rule with one stay outside.
#[test]
fn hover_styles_apply_only_where_a_pointer_hovers() {
    let css = static_file("style.css").unwrap();
    let rules = css_selectors(css);
    let bare: Vec<&String> = rules
        .iter()
        .filter(|(within, sel)| {
            sel.contains(":hover")
                && !within
                    .iter()
                    .any(|w| w.starts_with("@media") && w.contains("hover: hover"))
        })
        .map(|(_, sel)| sel)
        .collect();
    assert!(
        bare.is_empty(),
        ":hover outside @media (hover: hover): {bare:?}"
    );
    assert!(
        rules.iter().filter(|(_, s)| s.contains(":hover")).count() >= 20,
        "the parser finds the hover rules"
    );
    for twin in [
        ".rail nav a[aria-current=\"page\"]",
        "button.browse-item:focus-visible",
        "button.term[aria-expanded=\"true\"]",
        "button.term.chip[aria-expanded=\"true\"]",
    ] {
        assert!(
            rules
                .iter()
                .any(|(within, s)| s == twin && within.is_empty()),
            "{twin} applies without hover"
        );
    }
    // A line chart scrolls up and down and pinch-zooms under a finger and scrubs sideways
    // (on the svg: Chrome ignores touch-action on its shapes).
    assert!(css.contains(
        "svg.thr-chart:not(.pb-scatter), .thr-chart .thr-hit { touch-action: pan-y pinch-zoom; }"
    ));
}

/// Whether `value` holds a plain `vh` length (`65vh`, `100vh`; not `dvh` / `svh` / `lvh`).
fn plain_vh(value: &str) -> bool {
    let b = value.as_bytes();
    value
        .match_indices("vh")
        .any(|(i, _)| i > 0 && b.get(i - 1).is_some_and(u8::is_ascii_digit))
}

#[test]
fn css_rules_reads_declarations_inside_media_blocks() {
    let rules = css_rules(
        "a { height: 1vh; /* x: 2vh; */ }\n@media (max-width: 1px) { b { max-height: 3vh; max-height: 3dvh } }",
    );
    assert_eq!(
        rules[0],
        vec![("height".to_string(), "1vh".to_string())],
        "comments are no declarations"
    );
    assert_eq!(rules[1].len(), 2);
    assert!(plain_vh("calc(100vh - 1rem)") && !plain_vh("90dvh") && !plain_vh("80svh"));
}

/// The Review legend's swatches and chips use `--rv-*`, the canvas draws with review.js
/// `COLORS`: each `--rv-<name>` token is the colour of the same name there (`sug-drop` =
/// `sugDrop`), so the legend shows what the frame shows.
#[test]
fn the_review_box_tokens_are_the_canvas_colours() {
    let css = static_file("style.css").unwrap();
    let js = static_file("review.js").unwrap();
    let colors = &js[js.find("var COLORS = {").unwrap()..];
    let colors = &colors[..colors.find("};").unwrap()];
    let mut seen = 0;
    for line in css.lines() {
        let Some((name, value)) = line
            .trim()
            .strip_prefix("--rv-")
            .and_then(|l| l.strip_suffix(';'))
            .and_then(|l| l.split_once(": "))
        else {
            continue;
        };
        if !value.starts_with('#') {
            continue;
        }
        let key = match name.split_once('-') {
            Some((a, b)) => format!("{a}{}{}", b[..1].to_uppercase(), &b[1..]),
            None => name.to_string(),
        };
        assert!(
            colors.contains(&format!("{key}: '{value}'")),
            "--rv-{name}: {value} is not COLORS.{key}"
        );
        seen += 1;
    }
    assert!(seen >= 10, "the tokens are found: {seen}");
}

/// One chip class (`.chip` + a tone) replaced the per-page ones, which style.css no longer
/// styles: no template, script or Rust string names them (scripts build class names too).
#[test]
fn no_page_names_a_removed_chip_class() {
    const REMOVED: [&str; 6] = [
        "rv-chip",
        "bn-chip",
        "cp-badge",
        "rv-hud-chip",
        "chip-nc",
        "chip-same",
    ];
    fn walk(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            let p = e.path();
            if p.is_dir() {
                walk(&p, out);
            } else if p
                .extension()
                .is_some_and(|x| x == "html" || x == "js" || x == "css" || x == "rs")
            {
                out.push(p);
            }
        }
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    for dir in ["templates", "assets", "src"] {
        walk(&root.join(dir), &mut files);
    }
    assert!(files.len() > 100, "{}", files.len());
    for f in files
        .iter()
        .filter(|f| !f.ends_with("server/pages/tests/style.rs"))
    {
        let text = std::fs::read_to_string(f).unwrap();
        for name in REMOVED {
            assert!(!text.contains(name), "{} names .{name}", f.display());
        }
    }
}

/// `button.term` resets colour, fill and border (0,1,1 beats `.chip`), so a chip that is also
/// a term (Compare's `same`, Tune's reasons) lost its look: a tone sets only `--chip-*`
/// tokens and the one rule that paints them also names `button.term.chip`, after the
/// `button.term` rules it must win against at equal specificity.
#[test]
fn a_term_chip_keeps_its_tone() {
    let css = static_file("style.css").unwrap();
    let rule = |selector: &str| -> (usize, &str) {
        let at = css
            .find(&format!("\n{selector} {{"))
            .unwrap_or_else(|| panic!("{selector}"));
        let body = &css[at..];
        (
            at,
            &body[body.find('{').unwrap() + 1..body.find('}').unwrap()],
        )
    };
    let (paint_at, paint) = rule(".chip, button.term.chip");
    for d in [
        "background: var(--chip-bg)",
        "color: var(--chip-fg)",
        "border: 1px solid var(--chip-bd)",
    ] {
        assert!(paint.contains(d), "{d}");
    }
    for before in ["button.term", "button.term[aria-expanded=\"true\"]"] {
        assert!(rule(before).0 < paint_at, "{before} comes first");
    }
    for tone in [
        ".chip",
        ".chip.ok",
        ".chip.warn",
        ".chip.bad",
        ".chip.info",
        ".chip.likely",
        ".chip.drawn",
        ".chip.refine",
    ] {
        let decls: Vec<_> = rule(tone)
            .1
            .split(';')
            .filter_map(|d| d.split_once(':'))
            .collect();
        assert_eq!(decls.len(), 3, "{tone}");
        for (prop, value) in decls {
            assert!(prop.trim().starts_with("--chip-"), "{tone} sets {prop}");
            assert!(
                value.trim().starts_with("var(--"),
                "{tone}: {value} is a token"
            );
        }
    }
}

/// Phones: `vh` is the tallest viewport (toolbars hidden), so a panel or dialog sized by it
/// runs under the browser's toolbars. Each such height is followed by a `dvh` / `svh` one in
/// the same rule (the `vh` stays first as the fallback). iOS inflates text in landscape
/// unless told not to.
#[test]
fn heights_follow_the_visible_screen_and_text_keeps_its_size() {
    let css = static_file("style.css").unwrap();
    let mut missing = Vec::new();
    for rule in css_rules(css) {
        for (i, (prop, value)) in rule.iter().enumerate() {
            if !matches!(prop.as_str(), "height" | "max-height" | "min-height") || !plain_vh(value)
            {
                continue;
            }
            let followed = rule
                .iter()
                .skip(i + 1)
                .any(|(p, v)| p == prop && (v.contains("dvh") || v.contains("svh")));
            if !followed {
                missing.push(format!("{prop}: {value}"));
            }
        }
    }
    assert!(
        missing.is_empty(),
        "vh without a dvh/svh after it: {missing:?}"
    );
    // The ones the phone pass is about, by name (the parser above could miss a rule).
    for needle in [
        "height: calc(100vh - 1rem); height: calc(100dvh - 1rem);",
        "height: 65vh;\n  height: 65dvh;",
        "max-height: calc(100vh - 24px); max-height: calc(100dvh - 24px);",
        ".browse-list { max-height: 60vh; max-height: 60dvh;",
    ] {
        assert!(css.contains(needle), "{needle}");
    }
    let html_rule = css_rules(css)
        .into_iter()
        .find(|r| r.iter().any(|(p, _)| p == "-webkit-text-size-adjust"))
        .expect("-webkit-text-size-adjust is set");
    assert!(
        html_rule
            .iter()
            .any(|(p, v)| p == "text-size-adjust" && v == "100%")
    );
    // The on-screen keyboard lets the sticky bars scroll away (live.js sets the class).
    assert!(css.contains("html.kb-open .action-bar { position: static; }"));
    assert!(
        static_file("live.js").is_some_and(|js| js.contains("PrismViewport")
            && js.contains("\"kb-open\"")
            && js.contains("\"--toc-h\""))
    );
}
