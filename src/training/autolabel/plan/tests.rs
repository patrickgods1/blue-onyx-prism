//! What a SAM 3 run without its weights is told ([`super::sam3_problem`]). The plans of real runs are
//! tested with the job.

use super::*;

#[test]
fn sam3_with_no_way_to_get_it_names_the_login() {
    let login = ShownCommand {
        command: "bop --config c.json hf-login".into(),
        note: "Run it in PowerShell.".into(),
    };
    let found =
        Lookup::Found(hf_token::HfToken::new("hf_x", hf_token::TokenSource::Saved).unwrap());
    // Files on disk are adopted, a token is worth a try.
    assert_eq!(sam3_problem(true, &Lookup::Missing, &login), None);
    assert_eq!(sam3_problem(false, &found, &login), None);

    let e = sam3_problem(false, &Lookup::Missing, &login).unwrap();
    for want in [
        "No Hugging Face token",
        "https://huggingface.co/facebook/sam3",
        "SAM License",
        "bop --config c.json hf-login",
        "Run it in PowerShell.",
        "--allow-large",
    ] {
        assert!(e.contains(want), "{want}: {e}");
    }
    // A login that exists but cannot be read says that instead.
    let unreadable = Lookup::Unreadable {
        source: hf_token::TokenSource::Saved,
        path: Some(Path::new("t").to_path_buf()),
        reason: "access denied".into(),
    };
    let e = sam3_problem(false, &unreadable, &login).unwrap();
    assert!(
        e.contains("access denied") && !e.contains("No Hugging Face"),
        "{e}"
    );
    assert!(e.contains("hf-login"), "{e}");
}
