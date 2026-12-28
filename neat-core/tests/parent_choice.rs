//! Choosing parents (NEAT-AI#4480).
//!
//! `golden/parent_choice.md` says where the recorded answers are from.

use neat_core::parent_choice::{
    AdvantageOptions, AdvantageShaping, FitnessRanking, ParentChoiceError, TournamentBounds,
    group_relative_advantages, most_diverse, shared_fitness, soft_compatibility_gate,
    tournament_size,
};
use serde_json::{Value, json};

const RECORDED: &str = include_str!("golden/parent_choice.json");

/// `case[key]`, with no score as not a number.
fn numbers(case: &Value, key: &str) -> Vec<f64> {
    let numbers = case[key].as_array().unwrap().iter();
    numbers.map(|n| n.as_f64().unwrap_or(f64::NAN)).collect()
}

/// `choose` with `case`'s draws, which it must use up.
fn with_draws<T>(case: &Value, choose: impl FnOnce(&mut dyn FnMut() -> f64) -> T) -> T {
    let mut draws = numbers(case, "draws").into_iter();
    let chosen = choose(&mut || draws.next().expect("too many draws"));
    assert_eq!(draws.len(), 0, "draws left");
    chosen
}

fn species(case: &Value) -> Vec<Option<usize>> {
    let species = case["species"].as_array().unwrap().iter();
    species
        .map(|name| name.as_str().map(|name| usize::from(name.as_bytes()[0])))
        .collect()
}

fn answer(kind: &str, case: &Value) -> Value {
    let number = |key: &str| case[key].as_f64();
    let count = |key: &str| case[key].as_u64().map(|count| count as usize);
    let ranking = || FitnessRanking::new(&numbers(case, "scores")).unwrap();
    let compatibilities = || numbers(case, "compatibilities");
    match kind {
        "power" => {
            let power = number("power").unwrap();
            json!(with_draws(case, |random| ranking().power(power, random)).unwrap())
        }
        "fitnessProportionate" => {
            json!(with_draws(case, |random| ranking().fitness_proportionate(random)).unwrap())
        }
        "tournament" => {
            let (size, probability) = (count("size").unwrap(), number("probability").unwrap());
            json!(
                with_draws(case, |random| {
                    ranking().tournament(size, probability, random)
                })
                .unwrap()
            )
        }
        "tournamentSize" => {
            let default = TournamentBounds::default();
            let bounds = TournamentBounds {
                min_size: count("minSize").unwrap_or(default.min_size),
                exponent: number("sqrtExponent").unwrap_or(default.exponent),
                cap_fraction: number("capFraction").unwrap_or(default.cap_fraction),
            };
            json!(tournament_size(count("population").unwrap(), &bounds))
        }
        "fitnessSharing" => {
            json!(shared_fitness(&numbers(case, "scores"), &species(case)).unwrap())
        }
        "groupRelativeAdvantage" => {
            let shaping = if case["shaping"] == "centredRank" {
                AdvantageShaping::CentredRank
            } else {
                AdvantageShaping::ZScore {
                    eps: number("eps").unwrap_or(1e-8),
                    clip: number("clip").unwrap_or(10.0),
                }
            };
            let options = AdvantageOptions {
                min_cohort_size: count("minCohortSize").unwrap_or(4),
                shaping,
            };
            json!(
                group_relative_advantages(&numbers(case, "scores"), &species(case), &options)
                    .unwrap()
            )
        }
        "softGate" => {
            let (power, tries) = (number("power").unwrap(), count("maxDraws").unwrap());
            let alike = compatibilities();
            json!(
                with_draws(case, |random| {
                    soft_compatibility_gate(alike.len(), power, tries, random, &mut |i| alike[i])
                })
                .unwrap()
            )
        }
        "mostDiverse" => {
            let alike = compatibilities();
            json!(most_diverse(alike.len(), &mut |i| alike[i]).unwrap())
        }
        _ => panic!("no such kind"),
    }
}

/// `a` with each number as JavaScript has it: one kind, so 1 is 1.0.
fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same(a, b))
        }
        _ => a.as_f64() == b.as_f64(),
    }
}

/// Every answer, and every draw, is the one that NEAT-AI's TypeScript recorded.
#[test]
fn gives_the_recorded_answers() {
    let recorded: Value = serde_json::from_str(RECORDED).unwrap();
    let mut wrong = Vec::new();
    let mut asked = 0;
    for (kind, cases) in recorded.as_object().unwrap() {
        for case in cases.as_array().unwrap() {
            asked += 1;
            let expected = &case["expected"];
            match std::panic::catch_unwind(|| answer(kind, case)) {
                Ok(answer) if same(&answer, expected) => {}
                answer => wrong.push(format!(
                    "{kind}: {}: {answer:?}, not {expected}",
                    case["name"]
                )),
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    assert_eq!(asked, 89);
}

#[test]
fn ranks_and_totals_the_scores() {
    let ranking = FitnessRanking::new(&[-2.0, 3.0, 1.0]).unwrap();
    assert_eq!(ranking.order(), [1, 2, 0]);
    assert_eq!(
        (ranking.min(), ranking.total(), ranking.adjusted_total()),
        (-2.0, 2.0, 8.0)
    );
    let positive = FitnessRanking::new(&[1.0, 2.0]).unwrap();
    assert_eq!(
        (positive.min(), positive.total(), positive.adjusted_total()),
        (0.0, 3.0, 3.0)
    );
}

/// Whatever stands for no score, nobody has worse, and choosing by score is then
/// choosing anyone.
#[test]
fn a_score_that_is_not_finite_is_no_score() {
    for none in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let ranking = FitnessRanking::new(&[none, 1.0, none, -1e300]).unwrap();
        assert_eq!(ranking.order(), [1, 3, 0, 2]);
        assert_eq!(ranking.total(), f64::NEG_INFINITY);
        let mut draws = [0.0, 0.5].into_iter();
        let chosen = ranking.fitness_proportionate(&mut || draws.next().unwrap());
        assert_eq!(chosen, Ok(0));

        let options = AdvantageOptions::default();
        let advantages = group_relative_advantages(&[none, 1.0], &[Some(0); 2], &options);
        assert_eq!(advantages, Ok(vec![None, Some(0.0)]));
        let shared = shared_fitness(&[none, 1.0], &[Some(0); 2]);
        assert_eq!(shared, Ok(vec![None, Some(0.5)]));
    }
}

/// A power of 0 or less sends every draw past the end, where the TypeScript
/// chose nobody.
#[test]
fn a_power_that_goes_past_the_end_takes_the_last() {
    let ranking = FitnessRanking::new(&[2.0, 1.0]).unwrap();
    for power in [0.0, -1.0] {
        assert_eq!(ranking.power(power, &mut || 0.5), Ok(1));
        assert_eq!(ranking.power(power, &mut || 0.0), Ok(1));
    }
}

#[test]
fn nobody_to_choose_from_is_an_error() {
    use ParentChoiceError::{EmptyTournament, NoCandidates};
    let ranking = FitnessRanking::new(&[1.0]).unwrap();
    let mut random = || 0.5;
    assert_eq!(FitnessRanking::new(&[]), Err(NoCandidates));
    assert_eq!(
        ranking.tournament(0, 0.5, &mut random),
        Err(EmptyTournament)
    );
    assert_eq!(most_diverse(0, &mut |_| 0.5), Err(NoCandidates));
    assert_eq!(
        soft_compatibility_gate(0, 1.0, 5, &mut random, &mut |_| 0.5),
        Err(NoCandidates)
    );
}

#[test]
fn refuses_a_callback_that_answers_out_of_range() {
    let ranking = FitnessRanking::new(&[2.0, 1.0]).unwrap();
    for bad in [-0.1, 1.0, f64::INFINITY] {
        let refused = Err(ParentChoiceError::BadDraw(bad));
        assert_eq!(ranking.power(1.0, &mut || bad), refused);
        assert_eq!(ranking.fitness_proportionate(&mut || bad), refused);
        assert_eq!(ranking.tournament(2, 0.5, &mut || bad), refused);
        assert_eq!(
            soft_compatibility_gate(2, 1.0, 5, &mut || bad, &mut |_| 0.5),
            refused
        );
    }
    for bad in [-0.1, 1.1] {
        let refused = Err(ParentChoiceError::BadCompatibility(bad));
        assert_eq!(most_diverse(2, &mut |_| bad), refused);
        assert_eq!(
            soft_compatibility_gate(2, 1.0, 5, &mut || 0.5, &mut |_| bad),
            refused
        );
    }
    assert!(ranking.power(1.0, &mut || f64::NAN).is_err());
    assert!(most_diverse(2, &mut |_| f64::NAN).is_err());
}

#[test]
fn refuses_species_that_do_not_go_with_the_scores() {
    let refused = Err(ParentChoiceError::SpeciesMismatch {
        scores: 2,
        species: 1,
    });
    assert_eq!(shared_fitness(&[1.0, 2.0], &[None]), refused);
    assert_eq!(
        group_relative_advantages(&[1.0, 2.0], &[None], &AdvantageOptions::default()),
        refused
    );
}

fn advantages(scores: &[f64], shaping: AdvantageShaping) -> Vec<f64> {
    let options = AdvantageOptions {
        shaping,
        ..AdvantageOptions::default()
    };
    let species = vec![Some(0); scores.len()];
    let advantages = group_relative_advantages(scores, &species, &options).unwrap();
    advantages.into_iter().map(Option::unwrap).collect()
}

/// A score measured against others does not change when all of them move by as much.
#[test]
fn an_advantage_is_only_over_the_others() {
    let scores = [1.5, 2.0, 3.5, 4.0, 6.0];
    let raised = scores.map(|score| score + 1000.0);
    let shaping = AdvantageShaping::default();
    let pairs = advantages(&scores, shaping).into_iter();
    for (a, b) in pairs.zip(advantages(&raised, shaping)) {
        assert!((a - b).abs() < 1e-9, "{a} {b}");
    }
}

/// One freak score moves nobody else, and the ranks cancel out.
#[test]
fn a_centred_rank_is_only_the_order() {
    let ranks = |scores: &[f64]| advantages(scores, AdvantageShaping::CentredRank);
    let plain = ranks(&[1.0, 2.0, 3.0, 4.0, 5.0]);
    assert_eq!(plain, [-0.5, -0.25, 0.0, 0.25, 0.5]);
    assert_eq!(ranks(&[1.0, 2.0, 3.0, 4.0, 1e9]), plain);
    let tied: f64 = ranks(&[3.0, 9.0, -2.0, 7.0, 7.0, 0.0]).iter().sum();
    assert!(tied.abs() < 1e-12, "{tied}");
}

/// The gate compares only whom it draws, and stops at the one it accepts.
#[test]
fn compares_no_more_than_it_must() {
    let mut compared = Vec::new();
    let mut draws = [0.9, 0.9, 0.1, 0.1].into_iter();
    let chosen =
        soft_compatibility_gate(10, 1.0, 5, &mut || draws.next().unwrap(), &mut |position| {
            compared.push(position);
            0.5
        });
    assert_eq!((chosen, compared), (Ok(1), vec![9, 1]));
}
