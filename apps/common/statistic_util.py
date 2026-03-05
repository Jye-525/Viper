import csv

class InferenceStatistics:
    def __init__(self) -> None:
        # saving the information of each inference request
        self.infer_reqs_header = ['timestamp', 'infer_no', 'ver', 'dur', 'dur_total', 'input_idx', 'infer_loss']
        self.infer_reqs = []
        # saving the summary of infer_reqs served by each model
        self.stats_header = ['model_ver', 'infers', 'dur']
        self.stats = []

    def add_infer_req(self, infer_req_info: list) -> None:
        self.infer_reqs.append(infer_req_info)

    def add_stats(self, stats: list) -> None:
        self.stats.append(stats)

    def save_statistics(self, file_path: str, logger) -> None:
        self.__save_infer_stats(file_path + "/infers_stats.csv")
        self.__save_stats(file_path + "/summary.csv")
        # calculate the accumulate inference error
        acc_infer_loss = sum(row[-1] for row in self.infer_reqs)
        logger.log("Accumulate inference error: %.3f" % acc_infer_loss)
        logger.log("Average inference error: %.3f" % (acc_infer_loss / len(self.infer_reqs)))

    def __save_infer_stats(self, file_name: str) -> None:
        with open(file_name, 'w') as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(self.infer_reqs_header)
            writer.writerows(self.infer_reqs)

    def __save_stats(self, file_name: str) -> None:
        with open(file_name, 'w') as f:
            writer = csv.writer(f)
            writer.writerow(self.stats_header)
            writer.writerows(self.stats)
