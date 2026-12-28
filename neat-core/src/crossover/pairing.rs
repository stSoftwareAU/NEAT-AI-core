//! Which neurons of two parents do most nearly the same.

use std::collections::HashMap;

use super::parent::Parent;

/// The number and the weight of each neuron that one hears.
pub(super) type Heard = Vec<(usize, f64)>;

/// Pair neurons of `one` with neurons of the `other`, each a parent and some of
/// its positions, until either has none left.
///
/// The most alike are paired first, by the angle between the weights of what they
/// hear. Those that have nothing in common are paired in order.
pub(super) fn pairs(
    (one, ones): (&Parent<'_>, &[usize]),
    (other, others): (&Parent<'_>, &[usize]),
) -> Vec<(usize, usize)> {
    let read = |parent: &Parent<'_>, places: &[usize]| -> Vec<(Heard, f64)> {
        let heard = places.iter().map(|&place| parent.heard(place));
        heard
            .map(|heard| (length(&heard), heard))
            .map(|(length, heard)| (heard, length))
            .collect()
    };
    let mut alike = Vec::new();
    let theirs = read(other, others);
    for (i, (heard, length)) in read(one, ones).into_iter().enumerate() {
        let weights: HashMap<usize, f64> = heard.into_iter().collect();
        for (j, (heard, their_length)) in theirs.iter().enumerate() {
            let both = heard
                .iter()
                .filter_map(|(from, weight)| Some(weights.get(from)? * weight));
            // Neither length is zero when this is more than zero.
            let likeness = both.sum::<f64>() / (length * their_length);
            if likeness > 0.0 {
                alike.push((likeness, i, j));
            }
        }
    }
    alike.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut found = Vec::with_capacity(ones.len().min(others.len()));
    let (mut left, mut right) = (vec![true; ones.len()], vec![true; others.len()]);
    for (_, i, j) in alike {
        if left[i] && right[j] {
            (left[i], right[j]) = (false, false);
            found.push((ones[i], others[j]));
        }
    }
    let rest = |places: &[usize], free: Vec<bool>| -> Vec<usize> {
        let places = places.iter().copied().zip(free);
        places
            .filter(|(_, free)| *free)
            .map(|(place, _)| place)
            .collect()
    };
    found.extend(rest(ones, left).into_iter().zip(rest(others, right)));
    found
}

fn length(heard: &Heard) -> f64 {
    heard
        .iter()
        .map(|(_, weight)| weight * weight)
        .sum::<f64>()
        .sqrt()
}
