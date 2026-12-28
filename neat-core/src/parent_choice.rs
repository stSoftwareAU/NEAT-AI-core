//! Which creatures become parents (NEAT-AI#4480).
//!
//! A candidate is its position in the caller's own order, and every answer is
//! one too. A score that is not finite is no score. A random source answers a
//! number in `[0, 1)` each time it is called.
//!
//! ```
//! use neat_core::parent_choice::FitnessRanking;
//!
//! let ranking = FitnessRanking::new(&[1.0, 9.0, 5.0])?;
//! assert_eq!(ranking.order(), [1, 2, 0]);
//! assert_eq!(ranking.power(4.0, &mut || 0.9)?, 2);
//! # Ok::<(), neat_core::parent_choice::ParentChoiceError>(())
//! ```

use std::collections::BTreeMap;
use std::fmt;

/// Why no parent could be chosen.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ParentChoiceError {
    /// There is nobody to choose from.
    NoCandidates,
    /// A tournament of nobody.
    EmptyTournament,
    /// The random source answered something outside `[0, 1)`.
    BadDraw(f64),
    /// A compatibility outside `[0, 1]`.
    BadCompatibility(f64),
    /// So many scores do not go with so many species.
    SpeciesMismatch {
        /// How many scores there are.
        scores: usize,
        /// How many species there are.
        species: usize,
    },
}

impl fmt::Display for ParentChoiceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoCandidates => write!(f, "there are no candidates to choose a parent from"),
            Self::EmptyTournament => write!(f, "a tournament needs at least one participant"),
            Self::BadDraw(draw) => {
                write!(
                    f,
                    "the random source answered {draw}, which is not in [0, 1)"
                )
            }
            Self::BadCompatibility(compatibility) => {
                write!(f, "a compatibility of {compatibility} is not in [0, 1]")
            }
            Self::SpeciesMismatch { scores, species } => {
                write!(f, "{scores} scores do not go with {species} species")
            }
        }
    }
}

impl std::error::Error for ParentChoiceError {}

type Random<'a> = &'a mut dyn FnMut() -> f64;
type Choice = Result<usize, ParentChoiceError>;

fn draw(random: Random) -> Result<f64, ParentChoiceError> {
    let draw = random();
    if (0.0..1.0).contains(&draw) {
        Ok(draw)
    } else {
        Err(ParentChoiceError::BadDraw(draw))
    }
}

/// One of `count`, which is not 0, with even odds.
fn any_of(count: usize, random: Random) -> Choice {
    Ok((draw(random)? * count as f64) as usize)
}

/// Candidates by score, best first, to choose many parents from.
#[derive(Debug, Clone, PartialEq)]
pub struct FitnessRanking {
    order: Vec<usize>,
    /// In `order`'s order. No score is `-∞`.
    scores: Vec<f64>,
    total: f64,
    min: f64,
}

impl FitnessRanking {
    /// Rank candidates by their scores. Equal scores keep the caller's order,
    /// and no score ranks last.
    ///
    /// # Errors
    /// [`ParentChoiceError::NoCandidates`].
    pub fn new(scores: &[f64]) -> Result<Self, ParentChoiceError> {
        if scores.is_empty() {
            return Err(ParentChoiceError::NoCandidates);
        }
        let score = |position: usize| {
            let score = scores[position];
            if score.is_finite() {
                score
            } else {
                f64::NEG_INFINITY
            }
        };
        let mut order: Vec<usize> = (0..scores.len()).collect();
        order.sort_by(|&a, &b| best_first(score(a), score(b)));
        Ok(Self {
            scores: order.iter().map(|&position| score(position)).collect(),
            total: (0..scores.len())
                .map(score)
                .fold(0.0, |total, score| total + score),
            min: (0..scores.len()).map(score).fold(0.0, f64::min),
            order,
        })
    }

    /// The candidates, best first.
    #[must_use]
    pub fn order(&self) -> &[usize] {
        &self.order
    }

    /// The sum of the scores: `-∞` when a candidate has none.
    #[must_use]
    pub fn total(&self) -> f64 {
        self.total
    }

    /// The lowest score, or 0 when none is negative.
    #[must_use]
    pub fn min(&self) -> f64 {
        self.min
    }

    /// The sum of the scores, each raised by as much as makes the lowest 0. Not
    /// a number when a candidate has no score.
    #[must_use]
    pub fn adjusted_total(&self) -> f64 {
        self.total + self.min.abs() * self.order.len() as f64
    }

    /// Choose by rank: the higher `power`, the likelier the best. One draw.
    ///
    /// # Errors
    /// [`ParentChoiceError::BadDraw`].
    pub fn power(&self, power: f64, random: &mut dyn FnMut() -> f64) -> Choice {
        let count = self.order.len();
        let rank = (draw(random)?.powf(power) * count as f64) as usize;
        Ok(self.order[rank.min(count - 1)])
    }

    /// Choose by score: twice the score, twice the odds. Negative scores are all
    /// raised first, so that the lowest is 0. One draw, and when it chooses
    /// nobody, a second for anyone: every score is then the same and not above 0,
    /// or a candidate has none.
    ///
    /// # Errors
    /// [`ParentChoiceError::BadDraw`].
    pub fn fitness_proportionate(&self, random: &mut dyn FnMut() -> f64) -> Choice {
        let sought = draw(random)? * self.adjusted_total();
        let mut passed = 0.0;
        for (rank, score) in self.scores.iter().enumerate() {
            passed += score + self.min.abs();
            if sought < passed {
                return Ok(self.order[rank]);
            }
        }
        Ok(self.order[any_of(self.order.len(), random)?])
    }

    /// Choose from `size` drawn at random, perhaps the same one twice, or as many
    /// as there are candidates. The best is taken with `probability`, else the
    /// next, and the last for certain. A draw for each who joins, then one for
    /// each who is considered.
    ///
    /// # Errors
    /// [`ParentChoiceError::BadDraw`], or `size` is 0.
    pub fn tournament(
        &self,
        size: usize,
        probability: f64,
        random: &mut dyn FnMut() -> f64,
    ) -> Choice {
        let count = self.order.len();
        let mut ranks = (0..size.min(count))
            .map(|_| any_of(count, random))
            .collect::<Result<Vec<_>, _>>()?;
        ranks.sort_by(|&a, &b| best_first(self.scores[a], self.scores[b]));
        for &rank in &ranks {
            if draw(random)? < probability {
                return Ok(self.order[rank]);
            }
        }
        let last = ranks.last().ok_or(ParentChoiceError::EmptyTournament)?;
        Ok(self.order[*last])
    }
}

fn best_first(a: f64, b: f64) -> std::cmp::Ordering {
    b.partial_cmp(&a).unwrap_or(std::cmp::Ordering::Equal)
}

/// How a tournament grows with the population.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TournamentBounds {
    /// The fewest who join.
    pub min_size: usize,
    /// `population ^ exponent` join, within the other two bounds.
    pub exponent: f64,
    /// The largest share of the population that joins, unless `min_size` is more.
    pub cap_fraction: f64,
}

impl Default for TournamentBounds {
    fn default() -> Self {
        Self {
            min_size: 3,
            exponent: 0.5,
            cap_fraction: 0.1,
        }
    }
}

/// How many should join a tournament. A population of one or two all joins,
/// whatever the bounds. The answer can be more than the population, and
/// [`FitnessRanking::tournament`] then takes as many as there are.
#[must_use]
pub fn tournament_size(population: usize, bounds: &TournamentBounds) -> usize {
    if population <= 2 {
        return population;
    }
    let count = population as f64;
    let grown = if bounds.exponent == 0.5 {
        count.sqrt()
    } else {
        count.powf(bounds.exponent)
    };
    (grown as usize)
        .min((count * bounds.cap_fraction) as usize)
        .max(bounds.min_size)
}

/// Each score shared among its species: divided by how many the species has, so
/// that a large one does not take over. `None` where there is no score or no
/// species.
///
/// # Errors
/// [`ParentChoiceError::SpeciesMismatch`].
pub fn shared_fitness(
    scores: &[f64],
    species: &[Option<usize>],
) -> Result<Vec<Option<f64>>, ParentChoiceError> {
    let members = by_species(scores, species)?;
    let share = |(score, species): (&f64, &Option<usize>)| {
        let size = members[&(*species)?].len();
        score.is_finite().then(|| score / size as f64)
    };
    Ok(scores.iter().zip(species).map(share).collect())
}

/// Each species' members.
fn by_species(
    scores: &[f64],
    species: &[Option<usize>],
) -> Result<BTreeMap<usize, Vec<usize>>, ParentChoiceError> {
    if scores.len() != species.len() {
        return Err(ParentChoiceError::SpeciesMismatch {
            scores: scores.len(),
            species: species.len(),
        });
    }
    let mut members: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (position, species) in species.iter().enumerate() {
        if let Some(species) = species {
            members.entry(*species).or_default().push(position);
        }
    }
    Ok(members)
}

/// How a score is measured against others.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AdvantageShaping {
    /// Standard deviations above their mean, as GRPO has it.
    ZScore {
        /// Added to the standard deviation.
        eps: f64,
        /// The furthest from 0 an answer goes. 0 and `∞` are no limit.
        clip: f64,
    },
    /// Its rank among them, from -0.5 for the lowest to 0.5 for the highest, so
    /// that one freak score does not flatten the rest (Salimans et al. 2017).
    /// Equal scores share the average of their ranks.
    CentredRank,
}

impl Default for AdvantageShaping {
    fn default() -> Self {
        Self::ZScore {
            eps: 1e-8,
            clip: 10.0,
        }
    }
}

impl AdvantageShaping {
    /// The advantage of each of these finite scores over the others. All are 0
    /// when there are no others, or no difference.
    fn shape(self, scores: &[f64]) -> Vec<f64> {
        if scores.len() < 2 {
            return vec![0.0; scores.len()];
        }
        match self {
            Self::ZScore { eps, clip } => z_scores(scores, eps, clip),
            Self::CentredRank => centred_ranks(scores),
        }
    }
}

fn z_scores(scores: &[f64], eps: f64, clip: f64) -> Vec<f64> {
    let count = scores.len() as f64;
    let mean = scores.iter().fold(0.0, |sum, score| sum + score) / count;
    let squares = scores.iter().map(|score| (score - mean) * (score - mean));
    let deviation = (squares.fold(0.0, |sum, square| sum + square) / count).sqrt();
    if deviation == 0.0 {
        return vec![0.0; scores.len()];
    }
    let limited = clip.is_finite() && clip > 0.0;
    let advantage = |score: &f64| {
        let advantage = (score - mean) / (deviation + eps);
        if limited {
            advantage.clamp(-clip, clip)
        } else {
            advantage
        }
    };
    scores.iter().map(advantage).collect()
}

fn centred_ranks(scores: &[f64]) -> Vec<f64> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| best_first(scores[b], scores[a]));
    let mut ranks = vec![0.0; scores.len()];
    let mut start = 0;
    for equal in order.chunk_by(|&a, &b| scores[a] == scores[b]) {
        let end = start + equal.len();
        let average = (start + end - 1) as f64 / 2.0;
        for &position in equal {
            ranks[position] = average / (scores.len() - 1) as f64 - 0.5;
        }
        start = end;
    }
    ranks
}

/// Which others a score is measured against, and how.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdvantageOptions {
    /// A species with fewer scores than this is measured against everyone.
    pub min_cohort_size: usize,
    /// How.
    pub shaping: AdvantageShaping,
}

impl Default for AdvantageOptions {
    fn default() -> Self {
        Self {
            min_cohort_size: 4,
            shaping: AdvantageShaping::default(),
        }
    }
}

/// How much better each candidate is than the rest of its species. `None` where
/// there is no score or no species.
///
/// # Errors
/// [`ParentChoiceError::SpeciesMismatch`].
pub fn group_relative_advantages(
    scores: &[f64],
    species: &[Option<usize>],
    options: &AdvantageOptions,
) -> Result<Vec<Option<f64>>, ParentChoiceError> {
    let shaped = |members: &mut dyn Iterator<Item = usize>| {
        let scored: Vec<usize> = members
            .filter(|&position| scores[position].is_finite())
            .collect();
        let cohort: Vec<f64> = scored.iter().map(|&position| scores[position]).collect();
        let advantages = options.shaping.shape(&cohort);
        scored.into_iter().zip(advantages).collect::<Vec<_>>()
    };
    let members = by_species(scores, species)?;
    let mut everyone = vec![None; scores.len()];
    for (position, advantage) in shaped(&mut (0..scores.len())) {
        everyone[position] = Some(advantage);
    }
    let mut advantages = vec![None; scores.len()];
    for members in members.into_values() {
        let own = shaped(&mut members.into_iter());
        let alone = own.len() >= options.min_cohort_size;
        for (position, advantage) in own {
            advantages[position] = if alone {
                Some(advantage)
            } else {
                everyone[position]
            };
        }
    }
    Ok(advantages)
}

/// How alike a candidate and the mother are, which must be in `[0, 1]`. Asked
/// only when needed, because comparing two large creatures takes time.
type Compatibility<'a> = &'a mut dyn FnMut(usize) -> f64;

fn compare(position: usize, compatibility: Compatibility) -> Result<f64, ParentChoiceError> {
    let answer = compatibility(position);
    if (0.0..=1.0).contains(&answer) {
        Ok(answer)
    } else {
        Err(ParentChoiceError::BadCompatibility(answer))
    }
}

/// Choose a father the mother is likely to be compatible with: anyone, accepted
/// with odds of his `compatibility ^ power`. After `max_draws` refusals it is the
/// [`most_diverse`]. Two draws for each try.
///
/// # Errors
/// There are no candidates, or an answer from a callback is out of range.
pub fn soft_compatibility_gate(
    count: usize,
    power: f64,
    max_draws: usize,
    random: &mut dyn FnMut() -> f64,
    compatibility: &mut dyn FnMut(usize) -> f64,
) -> Choice {
    if count == 0 {
        return Err(ParentChoiceError::NoCandidates);
    }
    for _ in 0..max_draws {
        let position = any_of(count, random)?;
        let odds = compare(position, compatibility)?.powf(power);
        if draw(random)? < odds {
            return Ok(position);
        }
    }
    most_diverse(count, compatibility)
}

/// The candidate least like the mother, and the first of those equally so. No
/// draw.
///
/// # Errors
/// There are no candidates, or a compatibility is out of range.
pub fn most_diverse(count: usize, compatibility: &mut dyn FnMut(usize) -> f64) -> Choice {
    if count == 0 {
        return Err(ParentChoiceError::NoCandidates);
    }
    let (mut least, mut lowest) = (0, 1.0);
    for position in 0..count {
        let answer = compare(position, compatibility)?;
        if answer < lowest {
            (least, lowest) = (position, answer);
        }
    }
    Ok(least)
}
