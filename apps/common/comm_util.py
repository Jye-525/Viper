import timeit
import datetime

class Logger():
    def __init__(self, app_name: str, log_path: str, rank: int = 0) -> None:
        import os
        import socket
        self.app_name = app_name
        self.rank = rank
        os.makedirs(log_path, exist_ok=True)
        log_file_name = os.path.join(log_path, "%s-node-%s-%d" % (self.app_name, socket.gethostname(), self.rank))
        self.fn = open(log_file_name, 'w')
        self.ts = timeit.default_timer()


    def log(self, msg: str, ref: float = 0.0) -> None:
        now = timeit.default_timer()
        if ref == 0.0:
            print("[%s][%3.f] Rank %d: %s" % (str(datetime.datetime.now()), now - self.ts, self.rank, msg), file=self.fn)
        else:
            print("[%s][%3.f][dur: %.3f] Rank %d: %s" % (str(datetime.datetime.now()), now - self.ts, now - ref, self.rank, msg), file=self.fn)
        # flush the log content to log file
        self.fn.flush()


def max_ndarray_size(ndarray_lst):
    max_size = 0
    for arr in ndarray_lst:
        if arr.size > max_size:
            max_size = arr.size
    return max_size

# parse commandline argument
def cmd_args_parser(app_defaults=None):
    """Parse command line arguments.

    Args:
        app_defaults: dict of per-app default overrides, e.g.
            {'epochs': 12, 'log_path': '/path/to/log', 'update_freq': 10000, ...}
    """
    import argparse

    defaults = {
        'epochs': 20,
        'log_path': '/home/jieye/triple_r/log/',
        'transfer_mode': 'pfs',
        'update_freq': 56,
        'data_path': '/lus/grand/projects/VeloC/jye/triple_r/data/',
        'max_bts': 216,
        'infer_reqs': 25000,
    }
    if app_defaults:
        defaults.update(app_defaults)

    parser = argparse.ArgumentParser(description="Commandline Argument Parser",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--conf-file', default="../prod_cons.yaml", help="prod_con config file")
    parser.add_argument('--model-path', default="/lus/grand/projects/VeloC/jye/triple_r/models", help="path to model")
    parser.add_argument('--model-name', default="simple_model", help="model's name")
    parser.add_argument('--save-fmt', default="h5", help="model's format")
    parser.add_argument('--base-lr', type=float, default=0.001, help="learning rate for a single GPU")
    parser.add_argument('--momentum', type=float, default=0.9, help="SGD momentum")
    parser.add_argument('--wd', type=float, default=0.00005, help="weight decay")
    parser.add_argument('--warmup-eps', type=int, default=2, help="warmup training epochs")
    parser.add_argument('--epochs', type=int, default=defaults['epochs'], help="training epochs")
    parser.add_argument('--bs', type=int, default=20, help="training batch size")
    parser.add_argument('--redis-ip', default="127.0.0.1", help="redis server ip")
    parser.add_argument('--log-path', default=defaults['log_path'], help="path to log")
    parser.add_argument('--transfer-mode', default=defaults['transfer_mode'], help="transfer mode: pfs, p2p-mem-cpu, p2p-mem-gpu, lowfive-pfs, lowfive-mem")
    parser.add_argument('--async-mode', action="store_true", help="Transfer data Asynchronously(valid for p2p-mem-cpu and p2p-mem-gpu)")
    parser.add_argument('--update-freq', type=int, default=defaults['update_freq'], help="Update the model after a fixed number of iterations")
    parser.add_argument('--data-path', default=defaults['data_path'], help="input data path")
    parser.add_argument('--max-bts', type=int, default=defaults['max_bts'], help="The max number of batches to train")
    parser.add_argument('--wt-hvd', action="store_true", help="Enable horovod")
    parser.add_argument('--dense', type=int, default=600, help="model dense numbers")
    parser.add_argument('--infer-methods', type=int, default=1, help="methods for measuring inference performance, 0: fixed duration, 1: fixed reqs")
    parser.add_argument('--infer-dur', type=int, default=60, help="inference duaration in seconds")
    parser.add_argument('--infer-reqs', type=int, default=defaults['infer_reqs'], help="inference requests")
    return parser.parse_args()
