use super::*;

#[test]
fn splitmix_is_deterministic_and_bounded_unit_interval() {
    let (mut s1, mut s2) = (42u64, 42u64);
    for _ in 0..64 {
        let (a, b) = (splitmix_next_f32(&mut s1), splitmix_next_f32(&mut s2));
        assert_eq!(a.to_bits(), b.to_bits());
        assert!((0.0..1.0).contains(&a));
    }
    assert_eq!(s1, s2);
}

#[test]
fn chain_walk_handles_full_accept_mid_reject_and_early_stop() {
    let draft = [TokenId(10), TokenId(11), TokenId(12), TokenId(13)];
    let full = walk_lane_verified_chain(
        &draft,
        &[TokenId(11), TokenId(12), TokenId(13), TokenId(99)],
        &[true, true, true, false],
        EmitVerdict::Continue,
    );
    assert_eq!(full.commit_indices, vec![0, 1, 2, 3]);
    assert_eq!(
        full.emitted_tokens,
        vec![TokenId(11), TokenId(12), TokenId(13), TokenId(99)]
    );
    assert_eq!(full.accepted_drafts, 3);
    assert!(full.keep_going);

    let mid = walk_lane_verified_chain(
        &draft,
        &[TokenId(11), TokenId(77), TokenId(88), TokenId(99)],
        &[true, false, true, false],
        EmitVerdict::Continue,
    );
    assert_eq!(mid.commit_indices, vec![0, 1]);
    assert_eq!(mid.emitted_tokens, vec![TokenId(11), TokenId(77)]);
    assert_eq!(mid.accepted_drafts, 1);

    let sub = walk_lane_verified_chain(
        &draft,
        &[TokenId(11), TokenId(12), TokenId(13), TokenId(99)],
        &[true, true, true, false],
        |_| EmitVerdict::RejectAndSubstitute(TokenId(500), true),
    );
    assert_eq!(sub.commit_indices, vec![0]);
    assert_eq!(sub.emitted_tokens, vec![TokenId(500)]);
    assert_eq!(sub.accepted_drafts, 0);
    assert!(sub.force_closed_think);
}
