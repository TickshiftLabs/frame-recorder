//! The writer's order rules. Frames arrive out of order, and some may never arrive; the video gets them strictly by
//! frame number. A frame still missing once more than `limit` later frames are waiting, or at the end, is filled with
//! its predecessor and reported, so the video keeps its length and timing and recorder.py can re-record just those.

use std::collections::BTreeMap;

/// What to write next.
#[derive(Debug, PartialEq)]
pub enum Put<T> {
    /// this frame, which becomes "the previous frame"
    Frame(T),
    /// the previous frame again, in place of a missing one
    Repeat,
    /// a copy of the earliest frame that did arrive, in place of a missing frame at the very start
    Early(T),
}

pub struct Order<T> {
    limit: usize,
    range: Option<(u32, u32)>,
    next: u32,
    waiting: BTreeMap<u32, T>,
    have_previous: bool,
    /// frames given up on and filled, in order
    pub missing: Vec<u32>,
    /// frames that arrived outside the range, or after their place was filled
    pub outside: u64,
    /// frames no longer needed: the caller may reuse their memory
    pub spare: Vec<T>,
}

impl<T: Clone> Order<T> {
    pub fn new(limit: usize) -> Self {
        Order { limit, range: None, next: 0, waiting: BTreeMap::new(), have_previous: false, missing: Vec::new(), outside: 0, spare: Vec::new() }
    }

    /// The frames to record: a .. b-1. Until it is known, frames wait.
    pub fn range(&mut self, a: u32, b: u32) {
        self.range = Some((a, b));
        self.next = a;
        let early: Vec<u32> = self.waiting.keys().copied().filter(|&k| k < a || k >= b).collect();
        self.outside += early.len() as u64;
        for k in early {
            self.spare.extend(self.waiting.remove(&k));
        }
    }

    /// Frame n arrived.
    pub fn frame(&mut self, n: u32, v: T) {
        match self.range {
            Some((a, b)) if n < a || n >= b || n < self.next => {
                self.outside += 1;
                self.spare.push(v);
            }
            _ => self.spare.extend(self.waiting.insert(n, v)),
        }
    }

    /// The next thing to write, if one can be written now; call until None. One at a time, so a copy (Early) is only
    /// made when its turn comes. finishing: no more frames will come, so give up on any still missing.
    pub fn pop(&mut self, finishing: bool) -> Option<Put<T>> {
        let (_, end) = self.range?;
        if self.next >= end {
            return None;
        }
        let put = if let Some(v) = self.waiting.remove(&self.next) {
            self.have_previous = true;
            Put::Frame(v)
        } else if (finishing || self.waiting.len() > self.limit) && self.have_previous {
            Put::Repeat
        } else if finishing && !self.have_previous && !self.waiting.is_empty() {
            Put::Early(self.waiting.values().next().unwrap().clone())
        } else {
            return None;
        };
        if !matches!(put, Put::Frame(_)) {
            self.missing.push(self.next);
        }
        self.next += 1;
        Some(put)
    }

    /// Every frame of the range has been handed out.
    pub fn complete(&self) -> bool {
        self.range.is_some_and(|(_, end)| self.next >= end)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Put::*;

    /// frames are their own numbers here
    fn order(limit: usize) -> Order<u32> {
        Order::new(limit)
    }

    /// everything that can be written now
    fn take(o: &mut Order<u32>, finishing: bool) -> Vec<Put<u32>> {
        std::iter::from_fn(|| o.pop(finishing)).collect()
    }

    #[test]
    fn frames_in_order_go_straight_out() {
        let mut o = order(90);
        o.range(0, 3);
        let mut out = vec![];
        for n in 0..3 {
            o.frame(n, n);
            out.extend(take(&mut o, false));
        }
        assert_eq!(out, vec![Frame(0), Frame(1), Frame(2)]);
        assert!(o.complete());
        assert!(o.missing.is_empty() && o.outside == 0);
    }

    #[test]
    fn frames_out_of_order_wait_for_their_turn() {
        let mut o = order(90);
        o.range(0, 3);
        o.frame(1, 1);
        assert_eq!(take(&mut o, false), vec![]);
        o.frame(0, 0);
        assert_eq!(take(&mut o, false), vec![Frame(0), Frame(1)]);
        o.frame(2, 2);
        assert_eq!(take(&mut o, false), vec![Frame(2)]);
        assert!(o.complete());
    }

    #[test]
    fn frames_before_the_range_is_known_wait_and_those_outside_it_are_spare() {
        let mut o = order(90);
        for n in [9, 11, 10, 20] {
            o.frame(n, n);
        }
        assert_eq!(take(&mut o, false), vec![], "nothing before the range");
        o.range(10, 12);
        assert_eq!(o.outside, 2);
        assert_eq!(o.spare, vec![9, 20]);
        assert_eq!(take(&mut o, false), vec![Frame(10), Frame(11)]);
        assert!(o.complete());
    }

    #[test]
    fn frames_outside_the_range_or_already_past_are_spare() {
        let mut o = order(90);
        o.range(10, 20);
        o.frame(10, 10);
        take(&mut o, false);
        for n in [5, 20, 25, 10] {
            o.frame(n, n);
        }
        assert_eq!(o.outside, 4);
        assert_eq!(o.spare, vec![5, 20, 25, 10]);
        assert_eq!(take(&mut o, false), vec![]);
    }

    #[test]
    fn a_frame_that_comes_twice_while_waiting_frees_the_first_copy() {
        let mut o = order(90);
        o.range(0, 3);
        o.frame(1, 1);
        o.frame(1, 101);
        assert_eq!(o.spare, vec![1]);
        o.frame(0, 0);
        assert_eq!(take(&mut o, false), vec![Frame(0), Frame(101)]);
    }

    #[test]
    fn a_frame_missing_at_the_end_is_filled_with_its_predecessor() {
        let mut o = order(90);
        o.range(0, 4);
        for n in [0, 1, 3] {
            o.frame(n, n);
        }
        assert_eq!(take(&mut o, false), vec![Frame(0), Frame(1)]);
        assert_eq!(take(&mut o, true), vec![Repeat, Frame(3)]);
        assert_eq!(o.missing, vec![2]);
        assert!(o.complete());
    }

    #[test]
    fn a_frame_missing_while_too_many_later_ones_wait_is_given_up_on() {
        let mut o = order(3);
        o.range(0, 10);
        o.frame(0, 0);
        assert_eq!(take(&mut o, false), vec![Frame(0)]);
        for n in 2..5 {
            o.frame(n, n);
            assert_eq!(take(&mut o, false), vec![], "{} waiting: not yet more than the limit", n - 1);
        }
        o.frame(5, 5);
        assert_eq!(take(&mut o, false), vec![Repeat, Frame(2), Frame(3), Frame(4), Frame(5)]);
        assert_eq!(o.missing, vec![1]);
        o.frame(1, 1); // too late: its place was filled
        assert_eq!(o.outside, 1);
    }

    #[test]
    fn missing_first_frames_take_the_earliest_that_arrived() {
        let mut o = order(90);
        o.range(0, 4);
        o.frame(2, 2);
        o.frame(3, 3);
        assert_eq!(take(&mut o, false), vec![]);
        assert_eq!(take(&mut o, true), vec![Early(2), Early(2), Frame(2), Frame(3)]);
        assert_eq!(o.missing, vec![0, 1]);
        assert!(o.complete());
    }

    #[test]
    fn missing_first_frames_wait_for_the_end_however_many_later_ones_wait() {
        let mut o = order(2);
        o.range(0, 10);
        for n in 1..8 {
            o.frame(n, n);
        }
        assert_eq!(take(&mut o, false), vec![], "no previous frame to repeat yet");
        o.frame(0, 0);
        assert_eq!(take(&mut o, false).len(), 8);
    }

    #[test]
    fn one_at_a_time_so_a_failed_write_leaves_the_rest_unwritten() {
        let mut o = order(90);
        o.range(0, 3);
        for n in 0..3 {
            o.frame(n, n);
        }
        assert_eq!(o.pop(false), Some(Frame(0)));
        assert!(!o.complete(), "the writer stopped here: frames 1 and 2 are not written");
    }

    #[test]
    fn nothing_arrived() {
        let mut o = order(90);
        o.range(0, 3);
        assert_eq!(take(&mut o, true), vec![]);
        assert!(!o.complete());
        let mut o = order(90);
        o.frame(0, 0);
        assert_eq!(take(&mut o, true), vec![], "no range: nothing to write");
        assert!(!o.complete());
    }
}
