//! `detection_clients` (config file only): who may call the open detection API
//! (`/v1/vision/*`), on top of the network rule (`server::network`).
//!
//! JSON shape, one of:
//! - `"this machine"`: loopback and this machine's own interface addresses (Blue Iris on the same
//!   computer often calls its LAN address). The default outside a container.
//! - `"lan"`: every client the network rule lets in. The default in a container
//!   (`BOP_IN_CONTAINER`), where every client arrives from the bridge network.
//! - a list of addresses and networks (`"192.168.1.20"`, `"192.168.5.0/24"`; parsed like
//!   `allowed_networks`, [`super::parse_network`]), which may hold the word `"this machine"` too:
//!   `["this machine", "192.168.1.20"]`.
//!
//! Absent from the file = the default for where the service runs ([`DetectionClients::effective`]),
//! so a container's config and a native one never write a default into each other. The decision
//! itself is `server::network::clients`.

use serde::de::{self, Deserializer, SeqAccess, Visitor};
use serde::ser::{SerializeSeq, Serializer};
use std::fmt;

/// The word for this machine (loopback and its own interface addresses), alone or in a list.
pub const THIS_MACHINE: &str = "this machine";

/// The word for every client the network rule lets in.
pub const LAN: &str = "lan";

/// Most entries of a `detection_clients` list.
pub const MAX_DETECTION_CLIENTS: usize = 32;

/// Who may call the detection API (see the module doc).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DetectionClients {
    /// Loopback and this machine's own addresses.
    ThisMachine,
    /// Every client the network rule lets in.
    Lan,
    /// [`THIS_MACHINE`] and networks in network form (`192.168.1.20/32`), as stored by
    /// [`DetectionClients::normalized`]; an entry that does not parse is kept as written so
    /// [`DetectionClients::validate`] can name it.
    List(Vec<String>),
}

impl DetectionClients {
    /// The setting in effect: the configured one, else `lan` in a container and `this machine`
    /// everywhere else.
    pub fn effective(configured: Option<&Self>, in_container: bool) -> Self {
        match configured {
            Some(c) => c.clone(),
            None if in_container => Self::Lan,
            None => Self::ThisMachine,
        }
    }

    /// The list form: entries trimmed, the word lower-cased, networks in network form, the first
    /// of equal entries only. The words are left alone.
    #[must_use]
    pub fn normalized(&self) -> Self {
        let Self::List(entries) = self else {
            return self.clone();
        };
        let mut out: Vec<String> = Vec::with_capacity(entries.len());
        for e in entries {
            let n = if e.trim().eq_ignore_ascii_case(THIS_MACHINE) {
                THIS_MACHINE.to_string()
            } else {
                super::parse_network(e).map_or_else(|_| e.trim().to_string(), |n| n.to_string())
            };
            if !out.contains(&n) {
                out.push(n);
            }
        }
        Self::List(out)
    }

    /// A list holds at least one and at most [`MAX_DETECTION_CLIENTS`] entries, each
    /// [`THIS_MACHINE`] or a network ([`super::parse_network`]).
    pub fn validate(&self) -> anyhow::Result<()> {
        let Self::List(entries) = self else {
            return Ok(());
        };
        if entries.is_empty() {
            anyhow::bail!(
                "detection_clients: the list is empty, which would refuse every caller, Blue Iris \
                 included; give \"this machine\", \"lan\" or the addresses that call it, such as \
                 [\"this machine\", \"192.168.1.20\"]"
            );
        }
        if entries.len() > MAX_DETECTION_CLIENTS {
            anyhow::bail!(
                "detection_clients: {} entries, at most {MAX_DETECTION_CLIENTS} are accepted; \
                 list whole networks (such as 192.168.1.0/24) or use \"lan\"",
                entries.len()
            );
        }
        for e in entries {
            if e.trim().eq_ignore_ascii_case(THIS_MACHINE) {
                continue;
            }
            if e.trim().eq_ignore_ascii_case(LAN) {
                anyhow::bail!(
                    "detection_clients: \"lan\" cannot be part of a list (it already allows every \
                     client of the local network); write \"detection_clients\": \"lan\" instead"
                );
            }
            super::parse_network(e).map_err(|m| anyhow::anyhow!("detection_clients: {m}"))?;
        }
        Ok(())
    }

    /// The parsed networks of a list (entries that do not parse open nothing) and whether it
    /// names this machine. `(true, [])` for [`Self::ThisMachine`]; [`Self::Lan`] has no list.
    pub fn networks(&self) -> (bool, Vec<ipnet::IpNet>) {
        match self {
            Self::ThisMachine => (true, Vec::new()),
            Self::Lan => (false, Vec::new()),
            Self::List(entries) => {
                let this = entries
                    .iter()
                    .any(|e| e.trim().eq_ignore_ascii_case(THIS_MACHINE));
                let nets = entries
                    .iter()
                    .filter_map(|e| super::parse_network(e).ok())
                    .collect();
                (this, nets)
            }
        }
    }

    /// The setting as JSON text, as the config file would hold it (`"this machine"`,
    /// `["this machine", "192.168.1.20/32"]`).
    pub fn json(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }

    /// The setting with `add` (single addresses) allowed too: what a refusal asks the user to
    /// write. `lan` already allows them and stays.
    #[must_use]
    pub fn with_addresses(&self, add: &[std::net::IpAddr]) -> Self {
        let mut entries = match self {
            Self::Lan => return Self::Lan,
            Self::ThisMachine => vec![THIS_MACHINE.to_string()],
            Self::List(e) => e.clone(),
        };
        for ip in add {
            entries.push(ipnet::IpNet::from(ip.to_canonical()).to_string());
        }
        Self::List(entries).normalized()
    }
}

impl serde::Serialize for DetectionClients {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::ThisMachine => s.serialize_str(THIS_MACHINE),
            Self::Lan => s.serialize_str(LAN),
            Self::List(entries) => {
                let mut seq = s.serialize_seq(Some(entries.len()))?;
                for e in entries {
                    seq.serialize_element(e)?;
                }
                seq.end()
            }
        }
    }
}

impl<'de> serde::Deserialize<'de> for DetectionClients {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = DetectionClients;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str(
                    "\"this machine\", \"lan\" or a list of addresses such as \
                     [\"this machine\", \"192.168.1.20\"]",
                )
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                let w = v.trim();
                if w.eq_ignore_ascii_case(THIS_MACHINE) {
                    Ok(DetectionClients::ThisMachine)
                } else if w.eq_ignore_ascii_case(LAN) {
                    Ok(DetectionClients::Lan)
                } else {
                    let shown: String = w.chars().take(100).collect();
                    Err(E::custom(format!(
                        "detection_clients: '{shown}' is neither \"this machine\" nor \"lan\"; a \
                         list of addresses goes in brackets, such as [\"this machine\", \
                         \"192.168.1.20\"]"
                    )))
                }
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut out = Vec::new();
                while let Some(e) = seq.next_element::<String>()? {
                    // Bounded: a list past the limit is refused by `validate` anyway.
                    if out.len() > MAX_DETECTION_CLIENTS {
                        continue;
                    }
                    out.push(e);
                }
                Ok(DetectionClients::List(out))
            }
        }
        d.deserialize_any(V)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(json: &str) -> Result<DetectionClients, String> {
        serde_json::from_str(json).map_err(|e| e.to_string())
    }

    #[test]
    fn the_three_shapes_round_trip() {
        assert_eq!(parse("\"this machine\""), Ok(DetectionClients::ThisMachine));
        assert_eq!(
            parse("\" This Machine \""),
            Ok(DetectionClients::ThisMachine)
        );
        assert_eq!(parse("\"LAN\""), Ok(DetectionClients::Lan));
        let list = parse("[\"this machine\", \"192.168.1.20\", \"10.1.2.3/24\"]").unwrap();
        let list = list.normalized();
        assert_eq!(
            list,
            DetectionClients::List(vec![
                "this machine".into(),
                "192.168.1.20/32".into(),
                "10.1.2.0/24".into()
            ])
        );
        for c in [DetectionClients::ThisMachine, DetectionClients::Lan, list] {
            assert_eq!(parse(&c.json()), Ok(c.clone()), "{}", c.json());
        }
        let e = parse("\"everyone\"").unwrap_err();
        assert!(
            e.contains("detection_clients") && e.contains("everyone"),
            "{e}"
        );
        assert!(parse("5").is_err());
    }

    #[test]
    fn lists_are_checked() {
        let list = |v: &[&str]| DetectionClients::List(v.iter().map(|s| s.to_string()).collect());
        assert!(list(&["this machine"]).validate().is_ok());
        assert!(list(&["192.168.1.20", "fd00::/8"]).validate().is_ok());
        for (bad, says) in [
            (list(&[]), "empty"),
            (list(&["lan"]), "\"lan\""),
            (list(&["garbage"]), "garbage"),
            (list(&["0.0.0.0/0"]), "every address"),
        ] {
            let e = bad.validate().unwrap_err().to_string();
            assert!(
                e.starts_with("detection_clients: ") && e.contains(says),
                "{e}"
            );
        }
        let many: Vec<String> = (0..=MAX_DETECTION_CLIENTS)
            .map(|i| format!("10.0.{i}.1"))
            .collect();
        assert!(DetectionClients::List(many).validate().is_err());
        assert!(DetectionClients::ThisMachine.validate().is_ok());
    }

    #[test]
    fn the_default_depends_on_where_it_runs() {
        assert_eq!(
            DetectionClients::effective(None, false),
            DetectionClients::ThisMachine
        );
        assert_eq!(
            DetectionClients::effective(None, true),
            DetectionClients::Lan
        );
        let set = DetectionClients::ThisMachine;
        assert_eq!(DetectionClients::effective(Some(&set), true), set);
    }

    #[test]
    fn a_refused_address_becomes_one_line() {
        let ip: std::net::IpAddr = "192.168.1.20".parse().unwrap();
        assert_eq!(
            DetectionClients::ThisMachine.with_addresses(&[ip]).json(),
            "[\"this machine\",\"192.168.1.20/32\"]"
        );
        let had = DetectionClients::List(vec!["10.0.0.0/8".into()]);
        assert_eq!(
            had.with_addresses(&[ip, "::ffff:192.168.1.20".parse().unwrap()])
                .json(),
            "[\"10.0.0.0/8\",\"192.168.1.20/32\"]"
        );
        assert_eq!(
            DetectionClients::Lan.with_addresses(&[ip]),
            DetectionClients::Lan
        );
        let (this, nets) =
            DetectionClients::List(vec!["this machine".into(), "10.0.0.0/8".into()]).networks();
        assert!(this);
        assert_eq!(nets, vec!["10.0.0.0/8".parse::<ipnet::IpNet>().unwrap()]);
    }
}
