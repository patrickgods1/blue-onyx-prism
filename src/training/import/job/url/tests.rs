//! Tests of what the provenance keeps of the site's metadata ([`super::site_info`]).

use super::*;

#[test]
fn the_site_info_leaves_out_the_event_and_file_and_warns_on_another_licence() {
    let ev = serde_json::json!({"event": "fetched", "file": "/w/download/v.mp4", "title": "A",
        "license": "Creative Commons Attribution license (reuse allowed)"});
    let (site, warning) = site_info(&ev, "", "CC BY 4.0");
    assert_eq!(
        site,
        serde_json::json!({"title": "A",
            "license": "Creative Commons Attribution license (reuse allowed)"})
    );
    assert_eq!(
        warning.as_deref(),
        Some(
            "the site reports the licence \"Creative Commons Attribution license (reuse \
             allowed)\"; you confirmed \"CC BY 4.0\" (both are in the provenance)"
        )
    );
    // The same licence, either inside the other (case aside), none or an empty one: no warning.
    for (reported, confirmed) in [
        ("CC BY 4.0", "cc by 4.0"),
        ("CC BY 4.0 International", "CC BY 4.0"),
        ("cc by", "CC BY 4.0"),
        ("", "CC BY 4.0"),
    ] {
        let ev = serde_json::json!({"event": "fetched", "license": reported});
        assert_eq!(
            site_info(&ev, "", confirmed).1,
            None,
            "{reported} / {confirmed}"
        );
    }
    let (site, warning) = site_info(&serde_json::json!({"event": "fetched"}), "", "CC BY 4.0");
    assert_eq!((site, warning), (serde_json::json!({}), None));
}

/// A site yt-dlp knows keeps its name, the video's ID and the page URL, which the licence belongs
/// to; a file or page it does not know (or does not name) loses the query.
#[test]
fn the_site_info_keeps_a_known_sites_page_and_drops_other_queries() {
    let page = "https://archive.example/details/x?item=7";
    let ev = |extractor: Option<&str>| {
        serde_json::json!({"event": "fetched", "extractor": extractor, "id": "x?item=7",
            "webpage_url": page})
    };
    let known = site_info(&ev(Some("archive.org")), "https://other.example/x", "CC0").0;
    assert_eq!(known["extractor"], "archive.org");
    assert_eq!(known["id"], "x?item=7");
    assert_eq!(known["webpage_url"], page);
    // Most names that end with `embed` are sites too.
    for name in ["RumbleEmbed", "tvp:embed"] {
        let site = site_info(&ev(Some(name)), "https://other.example/x", "CC0").0;
        assert_eq!(site["id"], "x?item=7", "{name}");
        assert_eq!(site["webpage_url"], page, "{name}");
    }
    // Many sites report no page of their own: yt-dlp gives the URL that was asked for.
    for asked in [page.to_string(), format!("{page}#t=3")] {
        let site = site_info(&ev(Some("archive.org")), &asked, "CC0").0;
        assert_eq!(site["webpage_url"], "https://archive.example/details/x");
    }
    for other in [
        Some("generic"),
        Some("Generic"),
        Some("html5"),
        Some("generic:quoted-html"),
        Some("PlyrEmbed"),
        Some(""),
        None,
    ] {
        let site = site_info(&ev(other), "https://other.example/x", "CC0").0;
        assert_eq!(site["id"], "x");
        assert_eq!(site["webpage_url"], "https://archive.example/details/x");
    }
    // An ID that is a piece of the query without the `?`: the page does not show it, so it goes.
    let ev = serde_json::json!({"extractor": "html5", "id": "SECRET-1",
        "webpage_url": "https://cam.example/watch.php?token=a/SECRET"});
    let site = site_info(&ev, "https://cam.example/watch.php?token=a/SECRET", "CC0").0;
    assert_eq!(
        site,
        serde_json::json!({"extractor": "html5", "webpage_url": "https://cam.example/watch.php"})
    );
}
