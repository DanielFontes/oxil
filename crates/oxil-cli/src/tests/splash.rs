use clap::Parser;

use crate::{Cli, Commands};

#[test]
fn splash_status_distinguishes_fallback_from_opt_out() -> Result<(), serde_json::Error> {
    use crate::client::HealthInfo;
    let legacy: HealthInfo = serde_json::from_str("{}")?;
    assert!(legacy.splash_m1.is_none());
    for (status, channels, label) in [
        ("off", 0, "off"),
        ("active", 6144, "6144 ANE channels"),
        ("fallback", 0, "WARNING"),
    ] {
        let health: HealthInfo = serde_json::from_value(serde_json::json!({
            "splash_m1": {"status": status, "ane_channels": channels, "hybrid_layers": 52}
        }))?;
        assert!(
            health
                .splash_m1
                .is_some_and(|s| s.summary().contains(label))
        );
    }
    Ok(())
}

#[test]
fn splash_m1_is_forwarded_to_server() {
    for action in ["start", "restart", "serve"] {
        let cli = Cli::parse_from(["oxil", action, "--splash-m1"]);
        assert!(matches!(
            cli.command,
            Commands::Start { extra } | Commands::Restart { extra } | Commands::Serve { extra }
                if extra == ["--splash-m1"]
        ));
    }
}
