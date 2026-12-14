//! The independent judge (JimboMind's `judge-v1`), applied to each side separately: a game is a Gold-stake win
//! when one of its actions ends the boss round of ante 8 without a game over, which is the one way the game raises
//! the ante from 8 to 9 (Mr. Bones' save included). No win flag of either side is read.

pub const WIN_ANTE: i32 = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Judge {
	ante: i32,
	pub won: bool,
}

impl Judge {
	pub fn new(start_ante: i32) -> Judge {
		Judge {
			ante: start_ante,
			won: false,
		}
	}

	/// One action: the ante after it, and whether it left the game in the round evaluation (a round ended
	/// without a game over). Returns whether the game is won so far.
	pub fn observe(&mut self, ante_after: i32, round_ended: bool) -> bool {
		if !self.won && round_ended && self.ante == WIN_ANTE && ante_after == WIN_ANTE + 1 {
			self.won = true;
		}
		self.ante = ante_after;
		self.won
	}

	pub fn ante(&self) -> i32 {
		self.ante
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn only_ending_the_ante_8_boss_round_wins() {
		let mut j = Judge::new(8);
		assert!(!j.observe(8, true), "a small blind of ante 8");
		assert!(!j.observe(8, false), "losing to the final boss raises no ante");
		let mut won = Judge::new(8);
		assert!(won.observe(9, true));
		assert!(won.observe(9, false), "what follows the win does not matter");
		let mut later = Judge::new(9);
		assert!(
			!later.observe(10, true),
			"an Endless Mode boss is not the Gold-stake win"
		);
	}
}
