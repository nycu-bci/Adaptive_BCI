"""
What the live model sends to Unity in the biased-feedback experiment.

No torch / EEG / Unity needed.

FixedRatio
    "num of every den" pattern with an integer counter (acc += num;
    acc >= den -> hit, acc -= den). Integer arithmetic, so 3/10 hits
    exactly at the 4th, 7th and 10th call (a float 0.3 would drift).
FlipCounter
    Bias runs. Each prediction of the suppressed hand adds 3 to
    self.flip_counter; when it reaches 10 that prediction is sent as the
    favoured hand and 10 is subtracted, so exactly 3 of every 10
    suppressed predictions are flipped. Favoured-hand predictions are
    never touched.
ShamSchedule
    Assisted calibration. Per run, each hand gets a fixed list of
    outcomes (18 successes of 24), shuffled with a seed built from
    subject / session / run, consumed in trial order.
FeedbackController
    One object shared by the live predictor thread and the TCP thread.
    Mode "real" sends the model's prediction; "flip" uses FlipCounter;
    "sham" sends, between START and END, the trial's planned outcome
    hand 8 of every 10 predictions (other hand 2 of 10), so the charging
    display looks real and Unity's weighted vote always gives the planned
    outcome. Outside a trial it sends the model's prediction.

Prediction coding (same as Unity LABEL): 0 = right hand, 1 = left hand.
"""

import random
import threading

RIGHT, LEFT = 0, 1


def suppressed_hand(bias):
    """Return the hand whose predictions are flipped on a `bias` day.

    A left-bias day favours the left hand (1) and suppresses the right
    hand (0); a right-bias day is the opposite.
    """
    if bias == "left":
        return RIGHT
    if bias == "right":
        return LEFT
    raise ValueError(f"bias must be 'left' or 'right', got {bias!r}")


class FixedRatio:
    def __init__(self, num, den):
        if not (0 <= num <= den and den > 0):
            raise ValueError(f"need 0 <= num <= den, got {num}/{den}")
        self.num, self.den = int(num), int(den)
        self.acc = 0

    def reset(self):
        self.acc = 0

    def next(self):
        self.acc += self.num
        if self.acc >= self.den:
            self.acc -= self.den
            return True
        return False


class FlipCounter:
    def __init__(self, suppressed, step=3, den=10):
        self.suppressed = int(suppressed)
        self.favored = 1 - self.suppressed
        self.step, self.den = int(step), int(den)
        self.flip_counter = 0
        self.n_suppressed = 0  # suppressed-hand predictions seen since reset
        self.n_flipped = 0

    def reset(self):
        self.flip_counter = 0
        self.n_suppressed = 0
        self.n_flipped = 0

    def transform(self, pred):
        """-> (sent, flipped)"""
        if pred != self.suppressed:
            return pred, False
        self.n_suppressed += 1
        self.flip_counter += self.step
        if self.flip_counter >= self.den:
            self.flip_counter -= self.den
            self.n_flipped += 1
            return self.favored, True
        return pred, False

    @property
    def ratio(self):
        return (
            self.n_flipped / self.n_suppressed if self.n_suppressed else None
        )


def sham_seed(subject, session, run):
    return int(subject) * 1_000_000 + int(session) * 1_000 + int(run)


class ShamSchedule:
    def __init__(self, seed, trials_per_hand=24, successes=18):
        if not 0 <= successes <= trials_per_hand:
            raise ValueError("successes must be between 0 and trials_per_hand")
        self.seed = seed
        rng = random.Random(seed)
        self.plan = {}
        for hand in (RIGHT, LEFT):
            outcomes = [True] * successes + [False] * (
                trials_per_hand - successes
            )
            rng.shuffle(outcomes)
            self.plan[hand] = outcomes
        self.used = {RIGHT: 0, LEFT: 0}

    def next_outcome(self, label):
        """Return the planned outcome of the next trial cued with `label`.

        Past the planned length every trial is a success.
        """

        label = int(label)
        i = self.used[label]
        self.used[label] += 1
        outcomes = self.plan[label]
        return outcomes[i] if i < len(outcomes) else True


class FeedbackController:
    MODES = ("real", "flip", "sham")

    def __init__(self):
        self._lock = threading.Lock()
        self.mode = "real"
        self.flip = None
        self.sham = None
        self.sham_ratio = FixedRatio(8, 10)
        self.trial = None  # (idx, label, target hand) while a sham trial runs
        self.sham_targets = {}  # trial idx -> (label, success, target hand)

    def set_real(self):
        with self._lock:
            self.mode, self.flip, self.sham, self.trial = (
                "real",
                None,
                None,
                None,
            )
            self.sham_targets = {}

    def set_flip(self, suppressed, step=3, den=10):
        with self._lock:
            self.mode, self.flip, self.sham, self.trial = (
                "flip",
                FlipCounter(suppressed, step, den),
                None,
                None,
            )
            self.sham_targets = {}

    def set_sham(self, schedule, send_num=8, send_den=10):
        with self._lock:
            self.mode, self.flip, self.sham, self.trial = (
                "sham",
                None,
                schedule,
                None,
            )
            self.sham_ratio = FixedRatio(send_num, send_den)
            self.sham_targets = {}

    def on_trial_start(self, idx, label):
        with self._lock:
            if self.mode != "sham" or label is None:
                return
            success = self.sham.next_outcome(label)
            target = int(label) if success else 1 - int(label)
            self.trial = (idx, int(label), target)
            self.sham_targets[idx] = (int(label), success, target)
            self.sham_ratio.reset()

    def on_trial_end(self, idx):
        with self._lock:
            if self.trial is not None and self.trial[0] == idx:
                self.trial = None

    def transform(self, pred):
        """Raw live prediction -> (value sent to Unity, changed?)."""
        with self._lock:
            if self.mode == "flip":
                return self.flip.transform(pred)
            if self.mode == "sham" and self.trial is not None:
                target = self.trial[2]
                sent = target if self.sham_ratio.next() else 1 - target
                return sent, sent != pred
            return pred, False

    def flip_summary(self):
        with self._lock:
            if self.mode != "flip":
                return None
            return {
                "suppressed": self.flip.suppressed,
                "n_suppressed": self.flip.n_suppressed,
                "n_flipped": self.flip.n_flipped,
                "ratio": self.flip.ratio,
            }
