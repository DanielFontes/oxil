use clap::Parser;

use crate::{Cli, Commands};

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
