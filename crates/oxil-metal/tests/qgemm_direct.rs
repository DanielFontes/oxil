//! Direct packed-weight NAX QGEMM parity (vs FP64 CPU) and cold-weight benchmarks.

#![allow(clippy::panic)] // test-only failure reporting with the offending case

use std::fmt::Write as _;

use oxil_metal::qgemm::{
    Case, Route, case_argmax_ids, case_bench_us, case_parity, direct_supported,
};

fn base(m: u32, n: u32, bits: u32, group_size: u32) -> Case {
    Case {
        m,
        n,
        k: 256,
        bits,
        group_size,
        ..Case::default()
    }
}

const WIDTHS: [u32; 2] = [4, 8];
const GROUPS: [u32; 3] = [32, 64, 128];
const ROWS: [u32; 18] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 100, 512,
];

fn run(case: &Case) -> f64 {
    case_parity(case).unwrap_or_else(|e| panic!("{e}: {case:?}"))
}

/// Direct output is FP32-accumulated and rounded once to 16 bits; it may not be worse than the
/// shipping route (small slack for rounding noise between two independently rounded outputs).
fn check_against_shipping(case: Case) {
    let shipping = run(&Case {
        route: Route::Legacy,
        ..case
    });
    let got = run(&case);
    assert!(got < 3e-3, "rel_l2 {got:.3e} {case:?}");
    assert!(
        got <= shipping * 1.02 + 1e-5,
        "direct {got:.3e} > shipping {shipping:.3e} {case:?}"
    );
}

fn matrix(n: u32, rows: &[u32]) {
    if !direct_supported() {
        return;
    }
    for bits in WIDTHS {
        for group_size in GROUPS {
            for &m in rows {
                let case = base(m, n, bits, group_size);
                check_against_shipping(Case {
                    route: Route::DirectSums,
                    ..case
                });
                if m <= 16 {
                    check_against_shipping(Case {
                        route: Route::DirectInKernel,
                        ..case
                    });
                }
            }
        }
    }
}

#[test]
fn direct_parity_n64() {
    matrix(64, &ROWS);
}

#[test]
fn direct_parity_n2048() {
    matrix(2048, &ROWS);
}

#[test]
fn direct_parity_n6656() {
    matrix(6656, &[1, 3, 8, 9, 16, 17, 33, 64]);
}

#[test]
fn direct_parity_partial_n_tile() {
    // 6720 = 52.5 x 128: the last column tile is shifted back over the previous one.
    matrix(6720, &[1, 5, 8, 15, 16, 31, 32, 33]);
}

#[test]
fn direct_parity_tiles_of_both_widths() {
    if !direct_supported() {
        return;
    }
    for tile_n in [64, 128] {
        for n in [64, 128, 192, 4096, 4160] {
            for m in [8, 17, 40] {
                check_against_shipping(Case {
                    route: Route::DirectSums,
                    tile_n,
                    ..base(m, n, 4, 64)
                });
            }
        }
    }
}

#[test]
fn direct_parity_group_counts_and_wide_k() {
    if !direct_supported() {
        return;
    }
    // 1, 3, 5 groups exercise the odd tail of the 2x unroll; 6656 is the long-K case.
    for (k, group_size) in [
        (64, 64),
        (192, 64),
        (320, 64),
        (384, 128),
        (6656, 128),
        (6656, 32),
    ] {
        for m in [8, 33] {
            let route = if m <= 16 {
                Route::DirectInKernel
            } else {
                Route::DirectSums
            };
            for route in [route, Route::DirectSums] {
                check_against_shipping(Case {
                    k,
                    route,
                    ..base(m, 256, 4, group_size)
                });
            }
        }
    }
}

#[test]
fn direct_parity_offsets_dtypes_and_windows() {
    if !direct_supported() {
        return;
    }
    for bits in WIDTHS {
        for (x_f16, w_f16, y_f16) in [
            (false, false, false),
            (true, false, false),
            (false, true, true),
            (true, true, true),
        ] {
            for m in [3, 8, 13, 16, 33] {
                let route = if m <= 16 {
                    Route::DirectInKernel
                } else {
                    Route::DirectSums
                };
                let case = Case {
                    x_f16,
                    w_f16,
                    y_f16,
                    x_off: 512,
                    w_off: 4096,
                    y_stride: 2200,
                    y_col_off: 77,
                    route,
                    ..base(m, 2048, bits, 64)
                };
                check_against_shipping(case);
                check_against_shipping(Case {
                    route: Route::DirectSums,
                    ..case
                });
            }
        }
    }
}

#[test]
fn direct_parity_split_vocabulary() {
    if !direct_supported() {
        return;
    }
    for bits in WIDTHS {
        for m in [1, 2, 4, 8, 16, 40] {
            for (prefix_rows, tail_start) in [(128, 1000), (200, 4096), (1984, 3000)] {
                let case = Case {
                    prefix_rows,
                    tail_start,
                    route: Route::DirectSums,
                    ..base(m, 2048, bits, 64)
                };
                check_against_shipping(case);
                let wrong = run(&Case {
                    argmax: true,
                    route: Route::Auto,
                    ..case
                });
                assert!(wrong == 0.0, "{wrong} wrong argmax rows {case:?}");
            }
        }
    }
}

/// A tail weight row holds the maximum logit: every kernel path must report its real vocabulary
/// id (`>= tail_start`), not the compact column.
#[test]
fn split_vocabulary_argmax_reports_real_tail_ids() {
    // (prefix, tail_start): a tail of 1920 columns, and one of 48 (too short for the direct kernel).
    for (prefix_rows, tail_start) in [(128, 4096), (2000, 3001)] {
        for bits in [2, 4, 6, 8] {
            for m in [1, 2, 3, 8, 16, 24] {
                for (route, metal3) in [
                    (Route::Auto, false),
                    (Route::AutoSums, false),
                    (Route::Legacy, false),
                    (Route::Skinny, false),
                    (Route::Auto, true),
                ] {
                    let case = Case {
                        k: 1024,
                        argmax: true,
                        route,
                        metal3,
                        prefix_rows,
                        tail_start,
                        peak_column: Some(prefix_rows + 37),
                        ..base(m, 2048, bits, 64)
                    };
                    let ids = case_argmax_ids(&case).unwrap_or_else(|e| panic!("{e}: {case:?}"));
                    assert_eq!(ids, vec![tail_start + 37; m as usize], "{case:?}");
                }
            }
        }
    }
}

/// Partial row tiles use dynamic extents: nothing past row `m` of `x` is readable or needed.
#[test]
fn direct_parity_tight_activation_buffers() {
    if !direct_supported() {
        return;
    }
    for bits in WIDTHS {
        for m in [1, 2, 3, 5, 7, 9, 13, 17, 33, 65, 100] {
            let case = Case {
                tight_x: true,
                route: Route::DirectSums,
                ..base(m, 2112, bits, 64)
            };
            check_against_shipping(case);
            if m <= 16 {
                check_against_shipping(Case {
                    route: Route::DirectInKernel,
                    ..case
                });
            }
            let wrong = run(&Case {
                k: 1024,
                argmax: true,
                route: Route::Auto,
                ..case
            });
            assert!(wrong == 0.0, "{wrong} wrong argmax rows {case:?}");
        }
    }
}

#[test]
fn routed_parity_with_and_without_handles() {
    for bits in WIDTHS {
        for m in [1, 2, 3, 4, 5, 8, 12, 16, 24, 64] {
            for n in [2048, 4096, 6656] {
                for route in [Route::Auto, Route::AutoSums] {
                    for tight_x in [false, true] {
                        let case = Case {
                            k: 1024,
                            route,
                            tight_x,
                            ..base(m, n, bits, 128)
                        };
                        let got = run(&case);
                        assert!(got < 4e-3, "rel_l2 {got:.3e} {case:?}");
                    }
                }
            }
        }
    }
}

#[test]
fn skinny_route_parity() {
    for bits in WIDTHS {
        for group_size in GROUPS {
            for m in [3, 4, 5, 8] {
                for n in [2048, 6720] {
                    let case = Case {
                        k: 1024,
                        route: Route::Skinny,
                        ..base(m, n, bits, group_size)
                    };
                    let got = run(&case);
                    assert!(got < 4e-3, "skinny rel_l2 {got:.3e} {case:?}");
                }
            }
        }
    }
}

#[test]
fn fused_argmax_matches_reference() {
    for bits in WIDTHS {
        for group_size in GROUPS {
            for m in [1, 2, 3, 5, 8, 9, 16, 24] {
                for n in [2048, 6720] {
                    for x_f16 in [false, true] {
                        let case = Case {
                            k: 1024,
                            argmax: true,
                            x_f16,
                            ..base(m, n, bits, group_size)
                        };
                        let wrong = run(&case);
                        assert!(wrong == 0.0, "{wrong} wrong rows {case:?}");
                    }
                }
            }
        }
    }
}

#[test]
fn mismatched_row_sum_handle_is_rejected() {
    if !direct_supported() {
        return;
    }
    let case = Case {
        route: Route::DirectSums,
        stale_handle: true,
        ..base(8, 2048, 4, 64)
    };
    let err = case_parity(&case)
        .err()
        .map(|e| e.to_string())
        .unwrap_or_default();
    assert!(err.contains("row-sum handle"), "got: {err}");
}

fn env_list(name: &str, default: &[u32]) -> Vec<u32> {
    std::env::var(name).map_or_else(
        |_| default.to_vec(),
        |v| v.split(',').filter_map(|x| x.parse().ok()).collect(),
    )
}

#[test]
#[ignore = "route sweep; run alone with --release -- --ignored --nocapture"]
fn bench_routes() {
    for k in env_list("BK", &[2048]) {
        for bits in env_list("BB", &[4]) {
            for gs in env_list("BG", &[128]) {
                for n in env_list("BN", &[6656]) {
                    for m in env_list("BM", &[8, 16, 512]) {
                        sweep_row(k, bits, gs, n, m);
                    }
                }
            }
        }
    }
}

fn sweep_row(k: u32, bits: u32, gs: u32, n: u32, m: u32) {
    let mk = |route, tile_n| Case {
        k,
        route,
        tile_n,
        ..base(m, n, bits, gs)
    };
    if env_list("BA", &[0]) == [1] {
        return argmax_row(k, bits, gs, n, m);
    }
    let mut cases = vec![("old", mk(Route::Legacy, 0)), ("auto", mk(Route::Auto, 0))];
    cases.push(("d64", mk(Route::DirectSums, 64)));
    if m <= 32 {
        cases.push(("d128", mk(Route::DirectSums, 128)));
    }
    if m <= 16 {
        cases.push(("ik", mk(Route::DirectInKernel, 0)));
    }
    if (3..=8).contains(&m) {
        cases.push(("sk", mk(Route::Skinny, 0)));
    }
    for conc in [1u32, 4] {
        // Interleaved rounds, keeping the best, so a co-tenant burst cannot favour one route.
        let mut best = vec![f64::MAX; cases.len()];
        for _ in 0..4 {
            for (slot, (_, case)) in best.iter_mut().zip(&cases) {
                match case_bench_us(case, conc, 8) {
                    Ok(us) => *slot = slot.min(us / 1000.0),
                    Err(e) => panic!("{e}"),
                }
            }
        }
        let mut row = format!("k{k} b{bits} gs{gs:<3} n{n:<5} m{m:<3} x{conc}");
        for ((label, _), v) in cases.iter().zip(&best) {
            let _ = write!(row, " {label}={v:.4}");
        }
        eprintln!("{row}");
    }
}

/// Fused `lm_head` argmax (serial: each one already ends in its own barrier).
fn argmax_row(k: u32, bits: u32, gs: u32, n: u32, m: u32) {
    let routes = [Route::Legacy, Route::Auto];
    let mut best = [f64::MAX; 2];
    for _ in 0..4 {
        for (slot, route) in best.iter_mut().zip(routes) {
            let case = Case {
                k,
                route,
                argmax: true,
                prefix_rows: env_list("BPRE", &[0])[0],
                tail_start: env_list("BTAIL", &[0])[0],
                ..base(m, n, bits, gs)
            };
            match case_bench_us(&case, 1, 6) {
                Ok(us) => *slot = slot.min(us / 1000.0),
                Err(e) => panic!("{e}"),
            }
        }
    }
    eprintln!(
        "k{k} b{bits} gs{gs:<3} n{n:<6} m{m:<3} argmax old={:.4} auto={:.4}",
        best[0], best[1]
    );
}
