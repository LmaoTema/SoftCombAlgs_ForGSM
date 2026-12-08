from concurrent.futures import ProcessPoolExecutor
import math
import os
import numpy as np


_WORKER_PIPELINE = None
_WORKER_CHANNEL_TYPE = None
_WORKER_AXIS_METRIC = None


def _initialize_worker(channel_type, axis_metric):
    global _WORKER_PIPELINE, _WORKER_CHANNEL_TYPE, _WORKER_AXIS_METRIC

    from main import build_pipeline
    from config import mode_params

    _WORKER_CHANNEL_TYPE = channel_type
    _WORKER_AXIS_METRIC = axis_metric

    _WORKER_PIPELINE = build_pipeline(mode = "none", channel_type=channel_type, mode_cfg=mode_params[channel_type])


def _run_worker_chunk(task):
    global _WORKER_PIPELINE

    if _WORKER_PIPELINE is None:
        raise RuntimeError("Worker Pipeline was not initialized")

    x_value, num_frames, seed, ber_config, frame_bits = task

    np.random.seed(int(seed))

    from drawber.berruler import BERRuler

    local_ber_config = dict(ber_config)
    local_ber_config["enable_log"] = False

    local_coded = BERRuler(**local_ber_config, channel_type=_WORKER_CHANNEL_TYPE, axis_metric=_WORKER_AXIS_METRIC)

    local_uncoded = BERRuler(**local_ber_config, channel_type=_WORKER_CHANNEL_TYPE, axis_metric=_WORKER_AXIS_METRIC)

    _WORKER_PIPELINE.prepare_point(x_value, local_coded)

    for _ in range(int(num_frames)):
        bits = np.random.randint(0, 2, int(frame_bits))

        result = _WORKER_PIPELINE.process(bits)

        _WORKER_PIPELINE.update_stats(local_coded, local_uncoded, result, bits)
        
    print(f"Worker PID: {os.getpid()}, "f"frames: {num_frames}")

    return {
        "coded_stats":          local_coded.stats,
        "uncoded_stats":        local_uncoded.stats,
        "channel_accumulator":  local_coded._channel_metric_accumulator,
        "frames_done":          local_coded.NumTrFrames,
    }


class ParallelSimulationManager:

    def __init__(self, channel_type, axis_metric, ber_config, num_workers=6, random_seed=239,):
        cpu_count = os.cpu_count() or 1

        self.num_workers = max(1, min(int(num_workers), cpu_count))

        self.random_seed = int(random_seed)
        self.ber_config = dict(ber_config)

        self.executor = ProcessPoolExecutor(max_workers=self.num_workers, initializer=_initialize_worker, initargs=(channel_type, axis_metric))

    @staticmethod
    def _remaining_frame_limit(ber_ruler, frame_bits):

        limits = []

        if np.isfinite(ber_ruler.MaxNumTrFrames):
            limits.append(int(ber_ruler.MaxNumTrFrames))

        if np.isfinite(ber_ruler.MaxNumTrBits):
            limits.append(int(math.ceil(float(ber_ruler.MaxNumTrBits) / frame_bits)))

        if not limits:
            return None

        max_frames = min(limits)

        return max(0, max_frames - ber_ruler.NumTrFrames)

    def _calculate_frames_per_task(self, remaining_frames):

        return max(1, math.ceil(remaining_frames / self.num_workers))

    @staticmethod
    def _merge_result(ber_ruler, ber_ruler_uncoded, result):

        ber_ruler.merge_stats(result["coded_stats"])
        ber_ruler_uncoded.merge_stats(result["uncoded_stats"])

        accumulator = result["channel_accumulator"]

        ber_ruler.merge_channel_accumulator(accumulator)
        ber_ruler_uncoded.merge_channel_accumulator(accumulator)

    def run_point(self, x_value, ber_ruler, ber_ruler_uncoded, frame_bits, point_index=0):

        round_index = 0

        while not ber_ruler.is_point_finished():

            remaining_frames = self._remaining_frame_limit(ber_ruler, frame_bits)

            if remaining_frames is not None:

                if remaining_frames <= 0:
                    break

                # Автоматически рассчитываем количество кадров
                # на один Worker.
                frames_per_task = self._calculate_frames_per_task(remaining_frames)

                # Общее количество кадров для этого раунда.
                round_frames = remaining_frames

            else:
                # Если ограничение по количеству кадров не задано,
                # обрабатываем по одному кадру на Worker за раунд.
                frames_per_task = 1
                round_frames = self.num_workers

            task_count = min(self.num_workers, round_frames)

            tasks = []

            # Распределяем кадры между Worker.
            base_count, remainder = divmod(round_frames, task_count)

            for worker_index in range(task_count):

                count = base_count + (1 if worker_index < remainder else 0)

                seed_seq = np.random.SeedSequence([self.random_seed, point_index, round_index, worker_index])
                seed = int(seed_seq.generate_state(1, dtype=np.uint32)[0])
                tasks.append((x_value, count, seed, self.ber_config, frame_bits))

            # Запускаем задачи параллельно.
            results = self.executor.map(_run_worker_chunk, tasks)

            # Объединяем статистику всех процессов.
            for result in results:
                self._merge_result(ber_ruler, ber_ruler_uncoded, result)

            round_index += 1

    def close(self):

        if self.executor is not None:
            self.executor.shutdown(wait=True, cancel_futures=True)
            self.executor = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
