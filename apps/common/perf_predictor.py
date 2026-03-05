class greedy_predictor:
    def __init__(self, init_loss, threshold=0.01) -> None:
        self.ckpt_intervals = []
        self.pre_ckpt_loss = init_loss
        self.threshold = threshold

    def is_checkpoint(self, loss):
        # check the improvement of current loss and previous checkpoint loss
        # if the improvement is larger than the threshold, return True
        if loss < self.pre_ckpt_loss and abs(loss - self.pre_ckpt_loss) > self.threshold:
            return True
        else:
            return False

    def update_ckpt(self, iters, loss):
        self.pre_ckpt_loss = loss
        self.ckpt_intervals.append(iters)
