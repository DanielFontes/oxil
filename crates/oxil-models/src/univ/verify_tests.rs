use super::{SplitMix64, UnivVerification, UniversalGenParams, verify_dflash_block};

fn verify(target: &UnivVerification, logits: &[f32]) -> (Vec<u32>, Vec<u32>) {
    let params = UniversalGenParams {
        max_tokens: 4,
        temperature: if logits.is_empty() { 0.0 } else { 1.0 },
        top_p: 1.0,
        top_k: 2,
        min_p: 0.0,
        presence_penalty: 0.0,
        seed: None,
        reasoning_effort: crate::chat_template::ReasoningEffort::Off,
        enable_thinking: false,
        stop: Vec::new(),
    };
    let mut emitted = [0; 16];
    let (n, path) = verify_dflash_block(
        &[0, 1, 2, 3],
        target,
        logits,
        5,
        logits.is_empty(),
        false,
        &params,
        None,
        &mut SplitMix64::new(42),
        &mut emitted,
    );
    (emitted[..n].to_vec(), path[..n].to_vec())
}

fn branched() -> UnivVerification {
    let mut target = UnivVerification {
        tree_depth: 2,
        ..Default::default()
    };
    target.nodes[..4].copy_from_slice(&[0, 1, 2, 4]);
    target.parents[..4].copy_from_slice(&[0, 0, 1, 0]);
    target
}

#[test]
fn sibling_is_only_reachable_from_the_anchor() {
    for (argmax, tree, expected, path) in [
        ([4, 2, 3, 0], true, vec![4, 0], vec![0, 3]),
        ([1, 4, 3, 0], true, vec![1, 4], vec![0, 1]),
        ([1, 2, 3, 0], true, vec![1, 2, 3], vec![0, 1, 2]),
        ([1, 2, 3, 0], false, vec![1, 2, 3, 0], vec![0, 1, 2, 3]),
        ([2, 1, 3, 0], true, vec![2], vec![0]),
    ] {
        let mut target = if tree {
            branched()
        } else {
            UnivVerification::default()
        };
        target.argmax = argmax.to_vec();
        assert_eq!(verify(&target, &[]), (expected, path));
    }
}

#[test]
fn correction_can_continue_below_an_alternate_parent() {
    let mut target = branched();
    target.nodes[..4].copy_from_slice(&[0, 1, 4, 2]);
    target.parents[..4].copy_from_slice(&[0, 0, 0, 2]);
    target.argmax = vec![4, 0, 2, 3];
    assert_eq!(verify(&target, &[]), (vec![4, 2, 3], vec![0, 2, 3]));
}

#[test]
fn sparse_and_dense_corrections_use_the_same_conditional_row() {
    let mut target = branched();
    let mut dense = [-100.0; 20];
    for (i, id) in [4, 2, 3, 0].into_iter().enumerate() {
        dense[i * 5 + id] = 0.0;
    }
    let expected = verify(&target, &dense);
    assert_eq!(expected, (vec![4, 0], vec![0, 3]));
    target.ids = vec![4, 2, 3, 0];
    target.offsets[..5].copy_from_slice(&[0, 1, 2, 3, 4]);
    assert_eq!(verify(&target, &[0.0; 4]), expected);
}
