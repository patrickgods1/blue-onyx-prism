//! What every page's base template (`templates/base.html`) needs: [`Page`], the rail item a page is
//! (`aria-current` on it), and [`RAIL`], the app-wide side rail itself, in one table so every page
//! draws the same rail and a test can walk every item.
//!
//! A page for nobody signed in (sign-in, first account, a refusal) is [`Page::SIGNED_OUT`]: no rail,
//! no restart indicator, no sign-out, no JSON links (nothing it could not open).

/// One item of the rail.
pub(crate) struct Item {
    /// The [`Page`] key that marks it current.
    pub(crate) key: &'static str,
    pub(crate) label: &'static str,
    /// The label under the icon on Review's narrow rail when `label` would wrap there; empty =
    /// `label` (the full one stays for screen readers).
    pub(crate) short: &'static str,
    pub(crate) href: &'static str,
    /// Its icon: the `d` of one stroked SVG path on a 24 x 24 grid.
    pub(crate) icon: &'static str,
    /// Its live badge's `data-badge` (`assets/shell.js` fills it from `GET /v1/train/summary`);
    /// empty for none.
    pub(crate) badge: &'static str,
}

/// A titled group of rail items; the first has no title.
pub(crate) struct Group {
    pub(crate) title: &'static str,
    pub(crate) items: &'static [Item],
}

const fn item(
    key: &'static str,
    label: &'static str,
    href: &'static str,
    icon: &'static str,
) -> Item {
    Item {
        key,
        label,
        short: "",
        href,
        icon,
        badge: "",
    }
}

const fn badged(item: Item, badge: &'static str) -> Item {
    Item { badge, ..item }
}

const fn shortened(item: Item, short: &'static str) -> Item {
    Item { short, ..item }
}

/// The rail, top to bottom. Jobs sits with Home and Test: its jobs come from every group (imports,
/// auto-label runs, dataset checks, training, benchmarks, exports), and its running-job badge stays
/// in view at the top.
pub(crate) const RAIL: &[Group] = &[
    Group {
        title: "",
        items: &[
            item("home", "Home", "/", "M3 11l9-8 9 8M5 9.5V20h5v-6h4v6h5V9.5"),
            item(
                "test",
                "Test",
                "/test",
                "M4 5h16v14H4zM4 15l4-4 4 4 3-3 5 5M15.5 9.5h.01",
            ),
            badged(
                item("jobs", "Jobs", "/train/jobs", "M3 12h4l3-7 4 14 3-7h4"),
                "jobs",
            ),
        ],
    },
    Group {
        title: "Data",
        items: &[
            item(
                "collect",
                "Collect",
                "/train/collect",
                "M3 8h4l2-3h6l2 3h4v11H3zM12 16.5a3.5 3.5 0 1 0 0-7 3.5 3.5 0 0 0 0 7z",
            ),
            item(
                "import",
                "Import",
                "/train/import",
                "M12 3v11M7.5 9.5L12 14l4.5-4.5M4 16v4h16v-4",
            ),
        ],
    },
    Group {
        title: "Label",
        items: &[
            item(
                "autolabel",
                "Auto-label",
                "/train/autolabel",
                "M12 3l1.8 4.7L18.5 9.5l-4.7 1.8L12 16l-1.8-4.7L5.5 9.5l4.7-1.8zM18 15l.9 2.1L21 18l-2.1.9L18 21l-.9-2.1L15 18l2.1-.9z",
            ),
            badged(
                item(
                    "review",
                    "Review",
                    "/train/review",
                    "M4 4h16v16H4zM8 12.5l3 3 5-6",
                ),
                "review",
            ),
            badged(
                item(
                    "refine",
                    "Refine",
                    "/train/refine",
                    "M10.5 17a6.5 6.5 0 1 0 0-13 6.5 6.5 0 0 0 0 13zM15.2 15.2L21 21",
                ),
                "refine",
            ),
        ],
    },
    Group {
        title: "Model",
        items: &[
            item(
                "dataset",
                "Dataset",
                "/train/dataset",
                "M4 6c0-1.7 3.6-3 8-3s8 1.3 8 3-3.6 3-8 3-8-1.3-8-3zM4 6v12c0 1.7 3.6 3 8 3s8-1.3 8-3V6M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3",
            ),
            item(
                "train",
                "Train",
                "/train/train",
                "M3 17l6-6 4 4 8-8M15 7h6v6",
            ),
            shortened(
                item(
                    "models",
                    "Trained models",
                    "/train/models",
                    "M12 2.5l8.5 4.75v9.5L12 21.5l-8.5-4.75v-9.5zM3.5 7.25L12 12l8.5-4.75M12 12v9.5",
                ),
                "Trained",
            ),
            item(
                "benchmark",
                "Benchmark",
                "/benchmark",
                "M4 20V11M10 20V4M16 20v-6M2 20h20",
            ),
        ],
    },
    Group {
        title: "System",
        items: &[
            item("stats", "Stats", "/stats", "M3 3v18h18M7 15l4-4 3 3 5-6"),
            item("logs", "Logs", "/logs", "M5 6h14M5 10h14M5 14h9M5 18h11"),
            item(
                "config",
                "Config",
                "/config",
                "M4 7h9M17 7h3M4 17h3M11 17h9M15 5v4M9 15v4",
            ),
        ],
    },
];

/// What every page's base template needs: which rail item it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Page {
    key: &'static str,
}

impl Page {
    /// A page for nobody signed in: no rail and nothing else that needs a session.
    pub(crate) const SIGNED_OUT: Page = Page { key: "" };

    /// A signed-in page no rail item stands for (the 404 page): the rail, none of it current.
    pub(crate) const UNLISTED: Page = Page { key: "unlisted" };

    /// The page of the rail item `key` (an [`Item::key`]; debug builds check it is one).
    pub(crate) fn new(key: &'static str) -> Self {
        debug_assert!(
            RAIL.iter().flat_map(|g| g.items).any(|i| i.key == key),
            "{key:?} is no rail item"
        );
        Page { key }
    }

    /// The rail item it is, whose link carries `aria-current="page"` (`""` for
    /// [`Page::SIGNED_OUT`]).
    pub(crate) fn key(&self) -> &'static str {
        self.key
    }

    /// Signed in: the rail, the restart indicator, Sign out and the footer's JSON links.
    pub(crate) fn signed_in(&self) -> bool {
        !self.key.is_empty()
    }

    /// The rail ([`RAIL`]), for the template.
    pub(crate) fn rail(&self) -> &'static [Group] {
        RAIL
    }
}

/// Test check: `html` (a page named `what`) draws the whole rail with `key`'s item alone current,
/// each titled group's list named by its title, the body marked with `key`, the shell's parts
/// (the drawer, the Menu button, the restart and live status slots) and one visible `<h1>`.
#[cfg(test)]
pub(crate) fn assert_rail(html: &str, key: &str, what: &str) {
    let start = html.find("<nav aria-label=\"Main\">").expect(what);
    let nav = &html[start..start + html[start..].find("</nav>").unwrap()];
    let items: Vec<&Item> = RAIL.iter().flat_map(|g| g.items).collect();
    assert_eq!(nav.matches("<li><a href=").count(), items.len(), "{what}");
    assert_eq!(nav.matches("aria-current=").count(), 1, "{what}: {nav}");
    let href = items.iter().find(|i| i.key == key).expect(key).href;
    // Every label; a short one beside its full one, which stays for screen readers.
    for i in &items {
        let label = if i.short.is_empty() {
            format!("<span>{}</span>", i.label)
        } else {
            format!(
                "<span class=\"rail-full\">{}</span><span class=\"rail-short\" \
                 aria-hidden=\"true\">{}</span>",
                i.label, i.short
            )
        };
        assert!(nav.contains(&label), "{what}: {label}");
    }
    assert!(
        nav.contains(&format!("<a href=\"{href}\" aria-current=\"page\">")),
        "{what}: {nav}"
    );
    for (n, g) in RAIL.iter().enumerate().filter(|(_, g)| !g.title.is_empty()) {
        let id = format!("rail-g{}", n + 1);
        assert!(
            nav.contains(&format!("id=\"{id}\">{}</p>", g.title))
                && nav.contains(&format!("<ul aria-labelledby=\"{id}\">")),
            "{what}: {}",
            g.title
        );
    }
    assert!(
        html.contains(&format!("<body class=\"shell\" data-page=\"{key}\">")),
        "{what}"
    );
    for id in ["rail-drawer", "rail-menu", "pending-restart", "live-status"] {
        assert!(html.contains(&format!("id=\"{id}\"")), "{what}: {id}");
    }
    assert_eq!(html.matches("<h1").count(), 1, "{what}: one h1");
    assert!(
        !html.contains("<h1 class=\"sr-only\""),
        "{what}: the h1 shows"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_rail_item_is_one_key_and_one_link() {
        let items: Vec<&Item> = RAIL.iter().flat_map(|g| g.items).collect();
        for (i, a) in items.iter().enumerate() {
            assert!(!a.key.is_empty() && a.href.starts_with('/'), "{}", a.key);
            assert!(!a.icon.is_empty(), "{}", a.key);
            for b in &items[i + 1..] {
                assert!(a.key != b.key && a.href != b.href, "{} / {}", a.key, b.key);
            }
        }
        assert_eq!(items.len(), 15);
        // The Train area's trained runs, apart from Config's Models; "Trained" on Review's rail.
        let models = items.iter().find(|i| i.key == "models").unwrap();
        assert_eq!((models.label, models.short), ("Trained models", "Trained"));
        let css = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/assets/style.css"))
            .unwrap();
        assert!(css.contains(".rail-short { display: none; }"));
        assert!(
            css.contains(
                ".shell[data-page=\"review\"] .rail-slot .rail-short { display: inline; }"
            )
        );
        assert!(RAIL[0].title.is_empty() && RAIL[1..].iter().all(|g| !g.title.is_empty()));
        assert!(!Page::SIGNED_OUT.signed_in() && Page::new("home").signed_in());
    }
}
