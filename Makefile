.PHONY: check fmt lint lines test build release install

check: fmt lint lines test

fmt:
	cargo fmt --all -- --check

lint:
	cargo clippy --workspace --all-targets -- -D warnings

lines:
	./scripts/check_line_limits.sh

test:
	cargo test --workspace

build:
	cargo build --workspace

release:
	cargo build --release --bin oxil --bin oxil-server --bin oxil-bench
	swiftc -O -framework AppKit -framework QuartzCore tools/oxil-notch/*.swift -o target/release/oxil-notch
	codesign --force --sign - target/release/oxil-notch

install: release
	mkdir -p $(HOME)/.local/bin
	install -m 755 target/release/oxil $(HOME)/.local/bin/oxil
	install -m 755 target/release/oxil-server $(HOME)/.local/bin/oxil-server
	install -m 755 target/release/oxil-notch $(HOME)/.local/bin/oxil-notch
	@echo "Installed oxil, oxil-server, and oxil-notch to $(HOME)/.local/bin"
