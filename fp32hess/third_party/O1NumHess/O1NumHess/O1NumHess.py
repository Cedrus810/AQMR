import numpy as np
import math
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed

import os
from pathlib import Path
import warnings
import time
import json
import shutil
from datetime import datetime

from .utils import getAbsPath
from typing import Any, Callable, List, Union, Dict, Sequence, Tuple


class O1NumHess:
    def __init__(
        self,
        x: Union[np.ndarray, np.matrix, List[float]],
        # /, # `/` only available in python >= 3.8
        grad_func: Callable[..., np.ndarray],
        verbosity: int = 0,
        **kwargs_for_grad_func,  # TODO kwargs for func g can be specified both here and called?
    ):
        self.verbosity = verbosity

        # TODO assert grad_func is callable

        # ensure x is valid
        self.x = np.array(x)
        assert self.x.size > 0
        # Check if dimension is valid: scalar has dimension=0 and will be excluded; 2D must be row vector, then flatten to 1D
        assert (self.x.ndim == 1) or (self.x.ndim == 2 and self.x.shape[0] == 1), f"the shape of input x: {self.x.shape} is invalid"
        if self.x.ndim == 2:
            self.x = self.x[0]

        # for gradient function
        self.grad_func = grad_func
        self.kwargs = kwargs_for_grad_func

        # checkpoint related
        self.task_config_json_name = "task.json"
        self.task_status = {
            "running": "running",
            "failed": "failed",
            "completed": "completed",
        }

        # regularization parameters for _genODLRHessian
        self.lam = 1e-2
        self.bet = 1.5

        # width of the middle range
        self.ddmax = 5.

        # convergence parameters for the low-rank part
        self.maxiter_LR = 100
        self.thresh_LR = 1e-8
        self.mingrad_LR = 1e-3

    def _init_task_config(self) -> Dict[str, Any]:
        """get null task configuration dict (both template and instance, all fields initialized to None)

        Initialize a task configuration dictionary with all fields set to None. This serves as a template for all calculation methods.

        All calculation methods should call this function to initialize their task configuration dictionary, and pass that dictionary to the _parallel_execute method. The _parallel_execute method will update fields like start_time based on the actual execution, and return the final task_config back to the calculation method. The calculation method can then update other fields as needed and save to file.
        """
        return {
            "task_name": None,        # str, task name
            "method": None,           # str, "single"/"double"/"o1numhess"
            "delta": None,            # float, perturbation step size
            "start_time": None,       # str, ISO format time
            "end_time": None,         # str, end time
            "total_tasks": None,      # int, total number of gradients
            "completed_tasks": None,  # int, number of completed gradients
            "core": None,             # int, number of cores per gradient
            "total_cores": None,      # int, total number of cores
            "first_x_size": None,     # int, size of first x (for verification)
            "status": None,           # str, "running"/"failed"/"completed"
            "hessian": None,          # List[List[float]], Hessian when completed
            "error": None,            # Dict, error information when failed
        }

    def setVerbosity(self, verbosity: int):
        """Set the verbosity level. TODO verbosity meanning

        Args:
            verbosity (int): New verbosity level.
        """
        self.verbosity = verbosity

    def setParams(
        self,
        lam: Union[float, None] = None,
        bet: Union[float, None] = None,
        ddmax: Union[float, None] = None,
        maxiter_LR: Union[int, None] = None,
        thresh_LR: Union[float, None] = None,
        mingrad_LR: Union[float, None] = None,
    ):
        if lam is not None:
            self.lam = lam
        if bet is not None:
            self.bet = bet
        if ddmax is not None:
            self.ddmax = ddmax
        if maxiter_LR is not None:
            self.maxiter_LR = maxiter_LR
        if thresh_LR is not None:
            self.thresh_LR = thresh_LR
        if mingrad_LR is not None:
            self.mingrad_LR = mingrad_LR

    @staticmethod
    def _getTaskDir(task_name: str) -> Path:
        """Return the task working directory path for a task name."""
        return getAbsPath(Path(f"_O1NH_{task_name}"))

    @staticmethod
    def deleteTaskDir(task_name: str) -> bool:
        """Delete the task working directory for a task name.

        - return True if the directory is successfully deleted,
        - False if the directory does not exist.
        - If the path exists but is not a directory, raise an error.
        """
        task_dir = O1NumHess._getTaskDir(task_name)
        if not task_dir.exists():
            return False
        elif task_dir.is_dir():
            shutil.rmtree(task_dir)
            return True
        else:
            raise FileNotFoundError(f"Path {task_dir} exists but is not a directory")

    @staticmethod
    def _save2json(obj: Dict, path: Union[Path, str] = ".", filename: str = ""):
        """**Safely** write a dict to JSON atomically via a temporary file. Used for saving config and result

        ``~`` in path will be expanded, and the final path will be absolute and normalized.

        Args:
            obj: Serializable object to write.
            path: Target folder.
            filename: Target filename.
        """
        if not isinstance(filename, str) or not filename:
            raise ValueError("filename invalid")
        path = getAbsPath(path)
        os.makedirs(path, exist_ok=True)

        # Ensure the final filename ends with .json
        if not filename.endswith('.json'):
            filename += '.json'

        temp = Path(path) / (filename + ".tmp")
        result = Path(path) / filename
        with open(temp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=4, ensure_ascii=False)
            # Flush the Python buffer to the OS
            f.flush()
            # Force the OS to write the data from RAM cache physically to the hard drive
            os.fsync(f.fileno())
        # Atomic rename to final filename
        temp.rename(result)

    @staticmethod
    def _save2npy(obj: np.ndarray, path: Union[Path, str] = ".", filename: str = ""):
        """**Safely** write an matrix to numpy format atomically via a temporary file. Used for saving gradient result

        ``~`` in path will be expanded, and the final path will be absolute and normalized.

        Args:
            obj: matrix to write.
            path: Target folder.
            filename: Target filename.
        """
        if not isinstance(filename, str) or not filename:
            raise ValueError("filename invalid")
        path = getAbsPath(path)
        os.makedirs(path, exist_ok=True)

        # Ensure the final filename ends with .npy
        if not filename.endswith('.npy'):
            filename += '.npy'

        temp = Path(path) / (filename + ".tmp")
        result = Path(path) / filename
        with open(temp, "wb") as f:
            np.save(f, obj, allow_pickle=False)
            # Flush the Python buffer to the OS
            f.flush()
            # Force the OS to write the data from RAM cache physically to the hard drive
            os.fsync(f.fileno())
        # Atomic rename to final filename
        temp.rename(result)

    def _execute_single_task(self, x: np.ndarray, index: int, core: int, task_dir: Union[Path, str]) -> np.ndarray:
        """Execute a single gradient calculation task and save the result"""
        # Execute gradient calculation
        grad_result = self.grad_func(x, index, core, **self.kwargs)
        self._save2npy(grad_result, task_dir, f"result_{index:06d}.npy")

        return grad_result

    def _deal_task_mode(
        self,
        task_name: str,
        task_config: dict,
        if_exists: str
    ) -> Union[None, np.ndarray]:
        """根据if_exists参数处理不同任务模式

        * 如果任务文件夹存在但不是文件夹，报错
        * 如果任务文件夹不存在，直接返回None，无事发生
        * 如果任务文件夹存在，读取并检测前后两次计算任务的关键参数（方法，总任务数量，首行大小 ）
        * 根据if_exists参数执行不同策略：
            - "ask"：
                * 询问用户选择继续/覆盖/报错
                * 根据任务文件是否存在，以及关键信息是否匹配，打印相关信息
                * 如果任务文件不存在，建议覆盖
                * 如果任务文件存在但关键信息不匹配，建议报错或者覆盖
                * 如果任务文件存在且关键信息匹配，读取任务状态推荐选项
                    - completed，直接询问用户，推荐选择继续，直接得到结果
                    - failed，之前报错，选择继续来重试
                    - running，之前中断，建议继续
                    - 其他情况，发出提示，建议覆盖
            - "error"：报错并停止执行
            - "overwrite"：删除任务文件夹，直接返回None，执行新的计算
            - "continue"模式：
                * 如果任务文件不存在
                    - 返回None，继续执行后续计算，已完成的部分会在后续函数中被读取并跳过计算；但由于缺乏任务文件记录关键信息，无法验证参数一致性，报warning并继续执行
                * 如果任务文件存在
                    - 关键信息不匹配，报错
                    - 关键信息匹配
                        * 若任务状态是running，返回None，继续执行后续计算，已完成的部分会在后续函数中被读取并跳过计算；
                        * 若任务状态是completed，直接读取并返回结果
                        * 若任务状态是failed，警告并继续
                        * 其他情况，警告并继续

        Args:

            if_exists (str): User-specified behavior mode, options:
                - "error": Raise error when task exists
                - "overwrite": Delete existing task and recalculate
                - "continue": Continue unfinished calculation
                - "ask": Ask user to choose
                - Other values will raise ValueError

        Returns:
            str: Specific execution mode, possible return values:
                - "error": Raise error and stop execution
                - "overwrite": Delete task folder and restart calculation
                - "continue": Read completed gradients and continue remaining calculation
        """
        task_dir = self._getTaskDir(task_name)

        # =========== if task folder does not exist, return None and do nothing
        if not task_dir.exists():
            return None
        # =========== if task folder exists, but not a folder, raise error
        elif task_dir.exists() and not task_dir.is_dir():
            raise FileExistsError(f"Task folder '{task_dir.name}' already exists but is not a folder, unable to continue. Please check the existing file and remove or rename it before continuing.")

        # =========== if task folder exists
        config_file = task_dir / self.task_config_json_name
        is_config_file_exists = config_file.is_file()

        if is_config_file_exists:
            old_config: dict = json.loads(config_file.read_text(encoding="utf-8"))
            old_method = old_config.get("method")
            old_total_tasks = old_config.get("total_tasks")
            old_x_size = old_config.get("first_x_size")
            old_delta = old_config.get("delta")
            old_stauts = old_config.get("status")

            is_consistent = (
                old_method == task_config["method"]
                and old_total_tasks == task_config["total_tasks"]
                and old_x_size == task_config["first_x_size"]
                and old_delta == task_config["delta"]
            )

        if if_exists == "ask":
            if not is_config_file_exists:
                print(f"Task '{task_dir.name}' already exists (but no status info).\n\tThis may indicate an unexpected situation, as the config file is missing. It is recommended to choose 'overwrite' to ensure a clean state.")
            elif is_config_file_exists and not is_consistent: # pyright: ignore[reportPossiblyUnboundVariable]
                print(f"Task '{task_dir.name}' already exists but with different parameters!!!")
                print(f"\tExisting task parameters:\n\t\tmethod: {old_method}\n\t\ttotal_tasks: {old_total_tasks}\n\t\tfirst_x_size: {old_x_size}\n\t\tdelta: {old_delta}\n\t\tstatus: {old_stauts}") # pyright: ignore[reportPossiblyUnboundVariable]
                print(f"\tCurrent task parameters:\n\t\tmethod: {task_config['method']}\n\t\ttotal_tasks: {task_config['total_tasks']}\n\t\tfirst_x_size: {task_config['first_x_size']}\n\t\tdelta: {task_config['delta']}") # pyright: ignore[reportPossiblyUnboundVariable]
                print("\tThis may indicate an unexpected situation, as the existing task has different key parameters. It is recommended to choose 'error' to avoid potential issues, or choose 'overwrite' to ensure a clean state.")
            elif is_config_file_exists and is_consistent: # pyright: ignore[reportPossiblyUnboundVariable]
                if old_stauts == self.task_status["completed"]: # pyright: ignore[reportPossiblyUnboundVariable]
                    print(f"Task '{task_dir.name}' already exists and is completed.")
                    print(f"\tExisting task parameters:\n\t\tmethod: {old_method}\n\t\ttotal_tasks: {old_total_tasks}\n\t\tfirst_x_size: {old_x_size}\n\t\tdelta: {old_delta}\n\t\tstatus: {old_stauts}\n\t\tstart_time: {old_config.get('start_time')}\n\t\tend_time: {old_config.get('end_time')}") # pyright: ignore[reportPossiblyUnboundVariable]
                    print("\tThis may indicate that the Hessian has already been calculated, and the current calculation may be redundant. It is recommended to choose 'continue' to read the existing result and skip calculation, or choose 'overwrite' to recalculate.")
                elif old_stauts == self.task_status["failed"]: # pyright: ignore[reportPossiblyUnboundVariable]
                    print(f"Task '{task_dir.name}' already exists but failed.")
                    print(f"\tExisting task parameters:\n\t\tmethod: {old_method}\n\t\ttotal_tasks: {old_total_tasks}\n\t\tfirst_x_size: {old_x_size}\n\t\tdelta: {old_delta}\n\t\tstatus: {old_stauts}\n\t\tstart_time: {old_config.get('start_time')}\n\t\tend_time: {old_config.get('end_time')}") # pyright: ignore[reportPossiblyUnboundVariable]
                    print(f"\t\terror info: {old_config.get('error')}") # pyright: ignore[reportPossiblyUnboundVariable]
                    print("\tThis may indicate that a previous calculation attempt was made but failed. Choose 'continue' to try again.")
                elif old_stauts == self.task_status["running"]: # pyright: ignore[reportPossiblyUnboundVariable]
                    print(f"Task '{task_dir.name}' already exists and is running.")
                    print(f"\tExisting task parameters:\n\t\tmethod: {old_method}\n\t\ttotal_tasks: {old_total_tasks}\n\t\tfirst_x_size: {old_x_size}\n\t\tdelta: {old_delta}\n\t\tstatus: {old_stauts}\n\t\tstart_time: {old_config.get('start_time')}") # pyright: ignore[reportPossiblyUnboundVariable]
                    print("\tThis may indicate that a previous calculation is still in aborted. Choose 'continue' to keep the existing calculation and continue unfinished, or choose 'overwrite' to start a new calculation.")
                else: # other unrecognized status
                    print(f"Task '{task_dir.name}' already exists with unrecognized status: {old_stauts}.") # pyright: ignore[reportPossiblyUnboundVariable]
                    print(f"\tExisting task parameters:\n\t\tmethod: {old_method}\n\t\ttotal_tasks: {old_total_tasks}\n\t\tfirst_x_size: {old_x_size}\n\t\tdelta: {old_delta}\n\t\tstatus: {old_stauts}\n\t\tstart_time: {old_config.get('start_time')}\n\t\tend_time: {old_config.get('end_time')}") # pyright: ignore[reportPossiblyUnboundVariable]
                    print("\tThis may indicate an unexpected situation, as the existing task has unrecognized status. It is recommended to check the existing task folder for potential issues, and choose 'overwrite' to ensure a clean state.")
            else: # This condition is not exists, just for syntax completeness
                print(f"Task '{task_dir.name}' already exists and is incomplete.")

            print()
            # Ask user
            while True:
                choice = input("What do you want to do? (c)ontinue / (o)verwrite / (e)rror: ").strip().lower()

                if choice in ("c", "continue"):
                    if_exists = "continue"
                    break
                elif choice in ("o", "overwrite"):
                    if_exists = "overwrite"
                    break
                elif choice in ("e", "error"):
                    if_exists = "error"
                    break
                else:
                    print("Invalid choice. Please enter 'c', 'o', or 'e'.")

        if if_exists == "error":
            raise RuntimeError(f"Task folder '{task_dir.name}' already exists, and user choose to raise error.")
        elif if_exists == "overwrite":
            # Delete old task folder, folder will be recreated later by caller function, return None to continue execution
            shutil.rmtree(task_dir)
            return None
        elif if_exists == "continue":
            if not is_config_file_exists:
                warnings.warn(f"Task folder '{task_dir.name}' exists but config file is missing, unable to verify parameter consistency. It is recommended to check the existing task folder for potential issues. Continuing with current calculation.", RuntimeWarning)
                return None
            elif is_config_file_exists and not is_consistent: # pyright: ignore[reportPossiblyUnboundVariable]
                raise ValueError(f"Task folder '{task_dir.name}' exists but with different key parameters, unable to continue calculation. It is recommended to check the existing task folder for potential issues, and choose 'overwrite' to ensure a clean state.")
            else: # exists and consistent
                if old_stauts == self.task_status["running"]: # pyright: ignore[reportPossiblyUnboundVariable]
                    # things all right, return and continue calculation
                    return None
                elif old_stauts == self.task_status["completed"]: # pyright: ignore[reportPossiblyUnboundVariable]
                    # directly read and return result, no need to continue calculation
                    hessian_file = task_dir / "hessian.npy"
                    if hessian_file.is_file():
                        hessian: np.ndarray = np.load(hessian_file, allow_pickle=False)
                    else:
                        warnings.warn(f"Task folder '{task_dir.name}' exists but does not contain hessian, unable to read existing result. It is recommended to check the existing task folder for potential issues, and choose 'overwrite' to ensure a clean state.\nNow continuing with current calculation.", RuntimeWarning)
                        return None
                    return np.array(hessian)
                elif old_stauts == self.task_status["failed"]: # pyright: ignore[reportPossiblyUnboundVariable]
                    warnings.warn(f"Task folder '{task_dir.name}' exists but with failed status, unable to verify existing result. It is recommended to check the existing task folder for potential issues, and choose 'overwrite' to ensure a clean state.\nNow continuing with current calculation.", RuntimeWarning)
                    return None
                else:
                    warnings.warn(f"Task folder '{task_dir.name}' exists but with unrecognized status: {old_stauts}, unable to verify existing result. It is recommended to check the existing task folder for potential issues, and choose 'overwrite' to ensure a clean state.\nNow continuing with current calculation.", RuntimeWarning) # pyright: ignore[reportPossiblyUnboundVariable]
                    return None
        else: # other unrecognized if_exists value
            raise ValueError(f"Invalid if_exists value: {if_exists}")

    def _parallel_execute(
        self,
        x_list: Union[Sequence[np.ndarray], np.ndarray],
        *,
        core: int = 1,
        total_cores: Union[int, None] = None, # pyright: ignore[reportRedeclaration]
        task_name: str = "hessian",
        task_config: Dict[str, Any],
    ) -> Tuple[List[np.ndarray], Dict[str, Any]]:
        """Execute multiple gradient calculations in parallel, supporting checkpoint restart and error handling

        This function is the core implementation of checkpoint restart functionality. It divides gradient
        calculation tasks into two phases for parallel execution: Phase 1 handles batches that can fully
        utilize CPU, Phase 2 redistributes cores for remaining tasks to fully utilize CPU resources.

        eg: 16 cores, 11 tasks, user specified core=4
        - Phase 1: 8 tasks with 4 cores each,
        - Phase 2: 16 cores devided into 3 remaining tasks -> [6, 5, 5] cores for each task

        Checkpoint restart mechanism:
        - Save task.json in task folder to record task configuration
        - Each gradient calculation is saved as an independent npy file immediately after completion
        - In continue mode, read completed gradients and only calculate remaining parts
        - If a gradient calculation fails, save failure status to task_result.json

        Parameters
        ----------
        x_list (List[np.ndarray])
            List of input vectors, each vector corresponds to a gradient calculation task
        core (int)
            Number of cores used for each gradient calculation
        total_cores (Union[int, None])
            Total number of cores, if None use os.cpu_count()
        task_name (str)
            Task name, used to create task folder `_O1NH_<task_name>`
        task_config (Dict[str, Any])
            Task configuration dict, used to save task configuration to file, should be initialized by caller and will be updated and returned by this function

        Returns
        -------
        result (List[np.ndarray])
            Gradient list, each element corresponds to gradient calculation result at corresponding position in x_list
        task_config (Dict[str, Any])
            Task configuration dict, updated with start_time and other parameters

        Raises
        ------
        RuntimeError:
            If any sub-task fails.
        TypeError:
            If ``core`` or ``total_cores`` has an invalid type.
        ValueError:
            If core/task configuration is inconsistent.
        TODO more specific error types and messages
        """
        # ==================== check the cores
        # ensure total_cores is legal
        cpu_count = os.cpu_count()
        if not isinstance(cpu_count, int):
            assert isinstance(total_cores, int), "Unable to obtain the maximum number of cores for the current computer, and total_cores has not been correctly set"
            if total_cores <= 0:
                raise ValueError(f"total_cores must > 0, {total_cores} is given")
            warnings.warn(f"Unable to obtain the maximum number of cores for the current computer, make sure total_cores ({total_cores}) is legal.", RuntimeWarning)
        else:
            if total_cores is None:
                warnings.warn(f"total_cores ({total_cores}) is not set or unknown, os.cpu_count() ({os.cpu_count()}) is used.", RuntimeWarning)
                total_cores:int = cpu_count
            elif not isinstance(total_cores, int):
                raise TypeError(f"total_cores must be int, {type(total_cores)} is given.")
            else: # total_cores is int
                if not 1 <= total_cores <= cpu_count:
                    raise ValueError(f"total_cores ({total_cores}) must <= os.cpu_count() ({cpu_count}) and >= 1")

        # ensure core is legal
        if not isinstance(core, int):
            raise TypeError(f"core must be int, {type(core)} is given.")
        elif core < 0:
            raise ValueError(f"The number of cores specified by the user: {core} must > 0!")
        elif core > total_cores:
            raise ValueError(f"The number of cores specified by the user: {core} exceeds the total number of available cores: {total_cores}.")
        # If the number of cores specified by the user equals 0 or cannot divide exactly the total number of cores, warning
        if core == 0:
            warnings.warn(f"The number of cores specified by the user: {core} is 0, default value 1 will be use.", RuntimeWarning)
            core = 1
        elif total_cores % core != 0:
            warnings.warn(f"The number of cores specified by the user: {core} is not a divisor of the total number of cores: {total_cores}, may lead to performance issues.", RuntimeWarning)

        # ==================== Handle task folder existence and task.json configuration file
        task_dir = self._getTaskDir(task_name)

        if not task_dir.exists():
            os.makedirs(task_dir)
        elif not task_dir.is_dir():
            raise FileExistsError(f"Task folder '{task_dir.name}' already exists but is not a folder, unable to continue. Please check the existing file and remove or rename it before continuing.")

        # ==================== core variables initialization
        n = len(x_list)
        result:list[np.ndarray] = [None] * n # pyright: ignore[reportAssignmentType] # initialize result list with None, will be filled with actual gradient results after calculation or reading from completed files

        # ==================== for continue mode: clean temporary files and read completed gradients
        # Clean all temporary files, these files may be incomplete from last interrupted calculation
        for tmp_file in task_dir.glob("*.tmp"):
            os.remove(tmp_file)

        # Iterate through all tasks and read completed gradient results
        for i in range(n):
            result_file = task_dir / f"result_{i:06d}.npy"
            if result_file.exists():
                grad: np.ndarray = np.load(result_file, allow_pickle=False)
                if not isinstance(grad, np.ndarray):
                    raise TypeError(f"While trying to read completed gradient {i} (file result_{i:06d}.npy): expected type np.ndarray, but got {type(grad)}.\nTry to delete the task folder '{task_dir}' and rerun the calculation to fix potential issues with the existing result file.")
                # Verify gradient vector length matches input vector length
                if grad.size != x_list[i].size:
                    raise ValueError(f"While trying to read completed gradient {i} (file result_{i:06d}.npy): size mismatch. Expected {x_list[i].size}, found {grad.size}.\nTry to delete the task folder '{task_dir}' and rerun the calculation to fix potential issues with the existing result file.")
                result[i] = grad

        # ==================== Task start
        task_config["start_time"] = datetime.now().isoformat()
        task_config["status"] = self.task_status["running"]
        self._save2json(task_config, task_dir, self.task_config_json_name)

        # ==================== Execute remaining gradient calculations in parallel
        remaining_task_index = [idx for idx, res in enumerate(result) if res is None]
        finished_gradient = n - len(remaining_task_index)
        if finished_gradient > 0:
            if self.verbosity > 0: # TODO when to print
                print(f"Found {finished_gradient} completed tasks, continuing with remaining {n - finished_gradient} tasks")

        # Calculate parallel execution strategy: divide tasks into two phases
        # Phase 1: batches that can fully utilize CPU, allocated according to user-specified core count
        # Phase 2: tail tasks, redistribute core count to fully utilize CPU resources
        max_concurrent = total_cores // core  # Maximum number of concurrent tasks
        main_batch_index = len(remaining_task_index) // max_concurrent * max_concurrent  # Number of tasks in Phase 1
        tail_batch_index = len(remaining_task_index) % max_concurrent  # Number of tasks in Phase 2

        first_error = {
            "task_index": None,
            "error": None,
            "error_time": None,
        } # Record the first error that occurs

        # Phase 1: Handle batches that can fully utilize CPU
        if main_batch_index > 0:
            with ThreadPoolExecutor(max_workers=max_concurrent) as executor:
                future_to_idx = {
                    executor.submit(
                        self._execute_single_task,
                        x_list[idx],    # x
                        idx,            # index
                        core,           # core
                        task_dir,       # task_dir
                    ): idx
                    for idx in remaining_task_index[:main_batch_index]
                }

                for future in as_completed(future_to_idx):
                    idx = future_to_idx[future]
                    try:
                        result[idx] = future.result()
                        finished_gradient += 1
                    except CancelledError:
                        # Ignore the tasks that were successfully cancelled
                        continue
                    except Exception as e:
                        # Record first error but continue waiting for other tasks to complete
                        if first_error["task_index"] is None or first_error["task_index"] > idx:
                            first_error = {
                                "task_index": idx,
                                "error": str(e),
                                "error_time": datetime.now().isoformat(),
                            }

                        # Once an error occurs, cancel all other pending tasks in the queue
                        for f in future_to_idx:
                            f.cancel()

        # Phase 2: Handle remaining tail tasks, redistribute core count to fully utilize CPU
        if first_error["task_index"] is None and tail_batch_index > 0:
            # Calculate core count allocated to each task:
            # Base core count is total_cores // tail_batch_index
            # First total_cores % tail_batch_index tasks get 1 extra core
            # eg: 16 core with 3 tasks -> [6, 5, 5]
            core_list = [
                (total_cores // tail_batch_index) + 1
                if i < (total_cores % tail_batch_index)
                else (total_cores // tail_batch_index)
                for i in range(tail_batch_index)
            ]
            with ThreadPoolExecutor(max_workers=tail_batch_index) as executor:
                future_to_idx = {
                    executor.submit(
                        self._execute_single_task,
                        x_list[idx],    # x
                        idx,            # index
                        core_list[i],   # core
                        task_dir,       # task_dir
                    ): idx
                    for i, idx in enumerate(remaining_task_index[-tail_batch_index:])
                }

                for future in as_completed(future_to_idx):
                    idx = future_to_idx[future]
                    try:
                        result[idx] = future.result()
                        finished_gradient += 1
                    except CancelledError:
                        # Ignore the tasks that were successfully cancelled
                        continue
                    except Exception as e:
                        # Record first error but continue waiting for other tasks to complete
                        if first_error["task_index"] is None or first_error["task_index"] > idx:
                            first_error = {
                                "task_index": idx,
                                "error": str(e),
                                "error_time": datetime.now().isoformat(),
                            }

                        # Once an error occurs, cancel all other pending tasks in the queue
                        for f in future_to_idx:
                            f.cancel()

        # ==================== Error handling: if any task failed, save failure status and raise exception
        if finished_gradient != n:
            # Fill task result dictionary and record failure information
            task_config.update({
                "end_time": datetime.now().isoformat(),
                "completed_tasks": finished_gradient,
                "status": self.task_status["failed"],
                "hessian": None,
                "error": first_error if first_error["task_index"] is not None else {
                    "details": f"Unexpected error: finished_gradient ({finished_gradient}) does not match total tasks ({n}), but no exception was raised during task execution."
                },
            })
            # Save failure status to task_config.json, task folder will be preserved
            self._save2json(task_config, task_dir, self.task_config_json_name)
            if first_error["task_index"] is not None:
                raise RuntimeError(f"Task {first_error['task_index']} failed: {first_error['error']}\nSee {task_dir / self.task_config_json_name} for more information")
            else:
                raise RuntimeError(f"Unexpected error: finished_gradient ({finished_gradient}) does not match total tasks ({n}), but no exception was raised during task execution.")

        # ==================== All gradient calculations succeeded, return result list
        if self.verbosity > 4:
            print(f"Task {task_name} parallel part completed")

        return result, task_config

    def singleSide(
        self,
        delta: float = 1e-6,
        core: int = 0,
        total_cores: Union[int, None] = None,
        task_name: str = "singleSide",
        if_exists: str = "overwrite",
        keep_log: bool = False,
    ) -> np.ndarray:
        """Compute Hessian with single-sided finite differences.

        Formula:
            H[i, j] ~= (g_j(x + delta * e_i) - g_j(x)) / delta

        Args:
            delta: Finite-difference step size.
            core: Core count per gradient task.
            total_cores: Total cores available to this run.
            task_name: Checkpoint task name.
            if_exists: Existing-task behavior. # TODO how to supply options for users
            keep_log: Whether to keep the task log folder.

        Returns:
            The estimated Hessian matrix.
        """
        # ========== Generate task configuration (for _parallel_execute)
        n = len(self.x)
        task_config = self._init_task_config()
        task_config.update({
            "task_name": task_name,
            "method": "single",
            "delta": delta,
            "core": core,
            "total_cores": total_cores,
            "total_tasks": n + 1,       # total_tasks, single-sided method requires n+1 gradient calculations (x and x+Δx_i for i=1..n)
            "first_x_size": n,          # size of first x, used for verification in continue mode, should be consistent with the actual input vector size
            # start_time set by _parallel_execute
        })

        # ========== Check task mode
        result = self._deal_task_mode(task_name, task_config, if_exists)
        if isinstance(result, np.ndarray):
            # TODO verbose
            return result

        # ========== Generate perturbed coordinate list
        x_and_x_with_delta = [self.x, *(self.x + delta * np.eye(n))]
        # x_and_x_with_delta is like:  (n+1 row)
        # [(x1,    x2   , ..., xi   , ..., xn   ),
        #  (x1+Δx, x2   , ..., xi   , ..., xn   ),
        #  (x1   , x2+Δx, ..., xi   , ..., xn   ),
        #  (x1   , x2   , ..., xi+Δx, ..., xn   ),
        #  (x1   , x2   , ..., xi   , ..., xn+Δx)]

        # ========== Calculate gradients in parallel
        grad_and_grad_with_delta, task_config = self._parallel_execute(
            x_and_x_with_delta,
            core=core,
            total_cores=total_cores,
            task_name=task_name,
            task_config=task_config,
        )

        # ========== Calculate Hessian matrix
        # each line of x_and_x_with_delta will become grad here
        hessian:np.ndarray = (np.vstack(grad_and_grad_with_delta[1:]) - grad_and_grad_with_delta[0]) / delta # type: ignore
        # each line of np.vstack(grad_and_grad_with_delta[1:]) denotes g(..., x_i+Δx, ...)
        # each line minus grad_and_grad_with_delta[0] denotes g(..., x_i+Δx, ...) - g(..., x_i, ...)

        # ========== Save complete result
        task_dir = self._getTaskDir(task_name)
        self._save2npy(hessian, task_dir, "hessian.npy")
        task_config.update({
            "end_time": datetime.now().isoformat(),
            "completed_tasks": len(x_and_x_with_delta),
            "status": self.task_status["completed"],
            "hessian": hessian.tolist(),
        })
        self._save2json(task_config, task_dir, self.task_config_json_name)

        # ========== Delete task folder
        if not keep_log:
            self.deleteTaskDir(task_name)

        # ========== Return Hessian
        return hessian

    def doubleSide(
        self,
        delta: float = 1e-6,
        core: int = 0,
        total_cores: Union[int, None] = None,
        task_name: str = "doubleSide",
        if_exists: str = "overwrite",
        keep_log: bool = False,
    ) -> np.ndarray:
        """Compute Hessian with double-sided finite differences.

        Formula:
            H[i, j] ~= (g_j(x + delta * e_i) - g_j(x - delta * e_i)) / (2 * delta)

        Args:
            delta: Finite-difference step size.
            core: Core count per gradient task.
            total_cores: Total cores available to this run.
            task_name: Checkpoint task name.
            if_exists: Existing-task behavior.
            keep_log: Whether to keep the task log folder.

        Returns:
            The estimated Hessian matrix.
        """
        # ========== Generate task configuration (for _parallel_execute)
        n = len(self.x)
        task_config = self._init_task_config()
        task_config.update({
            "task_name": task_name,
            "method": "double",
            "delta": delta,
            "core": core,
            "total_cores": total_cores,
            "total_tasks": 2 * n,     # total_tasks, double-sided method requires 2n gradient calculations (x+Δx_i and x-Δx_i for i=1..n)
            "first_x_size": n,        # size of first x, used for verification in continue mode, should be consistent with the actual input vector size
            # start_time set by _parallel_execute
        })

        # ========== Check task mode
        result = self._deal_task_mode(task_name, task_config, if_exists)
        if isinstance(result, np.ndarray):
            # TODO verbose
            return result

        # ========== Generate perturbed coordinate list (double-sided)
        all_x_with_delta = [*(self.x + delta * np.eye(n)), *(self.x - delta * np.eye(n))]

        # ========== Calculate gradients in parallel
        all_grad_with_delta, task_config = self._parallel_execute(
            all_x_with_delta,
            core=core,
            total_cores=total_cores,
            task_name=task_name,
            task_config=task_config,
        )

        # ========== Calculate Hessian matrix
        hessian = (np.vstack(all_grad_with_delta[:n]) - np.vstack(all_grad_with_delta[n:])) / (2 * delta) # type: ignore
        # np.vstack(all_grad_with_delta[:n]) denotes g(..., x_i+Δx, ...)
        # np.vstack(all_grad_with_delta[n:]) denotes g(..., x_i-Δx, ...)
        # view the comments in singleSide() for more information

        # ========== Save complete result
        task_dir = self._getTaskDir(task_name)
        self._save2npy(hessian, task_dir, "hessian.npy")
        task_config.update({
            "end_time": datetime.now().isoformat(),
            "completed_tasks": len(all_x_with_delta),
            "status": self.task_status["completed"],
            "hessian": hessian.tolist(),
        })
        self._save2json(task_config, task_dir, self.task_config_json_name)

        # ========== Delete task folder
        if not keep_log:
            self.deleteTaskDir(task_name)

        # ========== Return Hessian
        return hessian

    def _neighborList(
        self,
        distmat: np.ndarray,
        dmax: float,
        eps: float = 1e-8,
    ) -> Sequence[Sequence]:
        """
        Neighbor list based on a distance matrix.
        (1) indices whose distances are < dmax are neighbors
        (2) If the above criterion gives a disconnected graph, add just enough linkages
            to make the graph connected, by following the minimum spanning tree of the graph
        Input:  x (the vector of variables)
                distmat (the distance matrix)
                dmax (distance criterion)
                eps (degeneracy criterion)
        Output: nblist (neighbor list, a list of differently sized lists;
                nblist[i] contains the list of indices that are neighbors of index i)
        """
        from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
        N = self.x.size
        nblist = []

        for i in range(N):
            nblist.append([])
            for j in range(N):
                if distmat[i, j] < dmax:
                    nblist[i].append(j)

        ncomp, labels = connected_components(distmat < dmax)
        maxdist = np.max(distmat)
        # constituent indices of each connected component
        comp_ind = [[]] * ncomp
        for i in range(ncomp):
            comp_ind[i] = np.nonzero(labels == i)[0].tolist()

        # for each pair of connected components, connect the closest pair(s) of indices
        # between this pair of connected components. Also record the closest contact distance
        distmat_comp = np.zeros([ncomp, ncomp])
        # iibest[i,j]: the list of indices of component i that are closest to component j
        iibest = {}
        for i in range(ncomp):
            for j in range(i + 1, ncomp):
                d = maxdist
                iibest[i, j] = []
                for ii in comp_ind[i]:
                    for jj in comp_ind[j]:
                        if distmat[ii, jj] < d - eps:
                            d = distmat[ii, jj]
                            iibest[i, j] = [ii]
                            iibest[j, i] = [jj]
                        elif distmat[ii, jj] < d + eps:  # account for distance degeneracy
                            if ii not in iibest[i, j]:
                                iibest[i, j].append(ii)
                            if jj not in iibest[j, i]:
                                iibest[j, i].append(jj)
                distmat_comp[i, j] = d
                distmat_comp[j, i] = d

        # generate minimum spanning tree
        tree = minimum_spanning_tree(distmat_comp).toarray()

        # connect the closest index pairs
        for i in range(ncomp):
            for j in range(i + 1, ncomp):
                if tree[i, j] >= 1e-8:  # components i and j are connected in the tree
                    for ii in iibest[i, j]:
                        for jj in iibest[j, i]:
                            if jj not in nblist[ii]:
                                nblist[ii].append(jj)
                            if ii not in nblist[jj]:
                                nblist[jj].append(ii)

        return nblist

    def _gen_displdir(
        self,
        nblist: Sequence[Sequence],
        H0: np.ndarray,
        displdir0: np.ndarray,
        eps: float = 1e-8,
        eps2: float = 1e-15,
    ) -> np.ndarray:
        '''
        Generate displacement directions for O1NumHess.
        Input:  x (the vector of variables)
                nblist (neighbor list)
                H0 (initial guess Hessian)
                displdir (the initial displacement directions provided by the user)
                eps (degeneracy threshold of patching together the local modes)
                eps2 (threshold of norm of ev)
        Output: displdir (updated displdir, including the original displdir)
        '''
        from scipy.linalg import orth
        N = displdir0.shape[0]
        Ndispl0 = displdir0.shape[1]

        # Allocate an array for all displacement directions, assuming the maximum possible
        # number of directions. Finally we'll truncate the array if necessary
        displdir = np.zeros([N, N])
        displdir[:, 0:Ndispl0] = displdir0

        early_break = True
        i = 0  # necessary in case N == Ndispl0
        for i in range(N - Ndispl0):
            # Generation of seed vectors
            ev = np.zeros(N)
            coverage = np.zeros(N)
            for j in range(N):
                # If the displacement directions already span the whole space spanned by
                # the indices in the local neighborhood of index i, skip
                nnb = len(nblist[j])
                if nnb <= i + Ndispl0:
                    continue
                submat = H0[np.ix_(nblist[j], nblist[j])]

                # Local projection
                proj = orth(displdir[np.ix_(nblist[j], range(i + Ndispl0))])
                proj = np.eye(nnb) - np.matmul(proj, proj.T)
                submat = np.matmul(proj, np.matmul(submat, proj.T))
                submat = 0.5 * (submat + submat.T)

                # Start an independent direction.
                # Use Hermitian diagonalization function to avoid complex eigenvaloues.
                loceig, locev = np.linalg.eigh(submat)
                locind = np.argmax(loceig)
                locev = locev[:, locind]

                # Fix sign
                ev1 = (coverage[nblist[j]] * ev[nblist[j]] + locev) / (coverage[nblist[j]] + 1)
                ev2 = (coverage[nblist[j]] * ev[nblist[j]] - locev) / (coverage[nblist[j]] + 1)
                norm1 = np.linalg.norm(ev1)
                norm2 = np.linalg.norm(ev2)
                if norm1 > norm2 + eps:
                    ev[nblist[j]] = ev1
                elif norm1 < norm2 - eps:
                    ev[nblist[j]] = ev2
                else:
                    # To make the result as deterministic as possible, here we arbitrarily
                    # choose to make the maximum element of locev positive
                    locind = np.argmax(abs(locev))
                    if locev[locind] > 0:
                        ev[nblist[j]] = ev1
                    else:
                        ev[nblist[j]] = ev2

                coverage[nblist[j]] += 1

            # project out previous displacement vectors
            for j in range(i + Ndispl0):
                ev -= np.dot(ev, displdir[:, j]) * displdir[:, j]
            n = np.linalg.norm(ev)
            if n < eps2:
                early_break = True
                break
            else:
                early_break = False

            ev /= n
            displdir[:, i + Ndispl0] = ev

        Ndispl = i + Ndispl0
        if not early_break:
            Ndispl += 1
        displdir = displdir[:, 0:Ndispl]

        return displdir

    def _vech0(self, H: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Compress the elements of H into a vector, considering:
        (1) Only those element where mask==True are kept
        (2) H is symmetrized, and then the symmetry of H is used.
        """
        H = (H + H.T) / 2.0
        return H[np.tril(mask)]

    def _inv_vech0(self, v: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        The inverse function of _vech0. Always returns a symmetric matrix.
        """
        N = mask.shape[0]
        H = np.zeros([N, N])
        H[np.tril(mask)] = v
        for i in range(1, N):
            H[0:i, i] = H[i, 0:i]
        #mask1 = np.tril(mask)
        #k = 0
        #for i in range(N):
        #    for j in range(i):
        #        if mask1[i,j]:
        #            H[i,j] = v[k]
        #            H[j,i] = v[k]
        #            k += 1
        return H

    def _genLocalHessian(
        self,
        distmat: np.ndarray,
        displdir: np.ndarray,
        g: np.ndarray,
        dmax: float,
    ) -> np.ndarray:
        """
        Given the distance matrix, a list of displacement directions, and the gradients
        along these displacement directions (divided by the step length), recover the
        Hessian, assuming that the latter is local.
        """

        if self.verbosity > 2:
            print('Enter _genLocalHessian')
            tstart = time.time()

        # Regularization term
        W2 = self.lam * np.maximum(0.0, distmat - dmax) ** (2.0 * self.bet)  # type: ignore

        # Prepare the RHS vector. This also gives the dimension of the problem
        RHS = np.matmul(g, displdir.T)
        RHS = (RHS + RHS.T) / 2.0
        mask: np.ndarray = distmat < (dmax + self.ddmax)  # type: ignore
        RHSv = self._vech0(RHS, mask)
        Ndim = RHSv.size

        # Define the MVP function as a LinearOperator
        from scipy.sparse.linalg import LinearOperator, gmres
        f1 = lambda v: np.matmul(np.matmul(self._inv_vech0(v, mask), displdir), displdir.T)
        f = lambda v: self._vech0(f1(v) + W2 * self._inv_vech0(v, mask), mask)
        A = LinearOperator((Ndim, Ndim), matvec=f) # pyright: ignore[reportCallIssue]

        # Call GMRES
        # TODO: implement preconditioner
        hnumv, info = gmres(A, RHSv, x0=RHSv, atol=1e-14, maxiter=1000)
        if info != 0:
            print("Warning: gmres returned with error code %d" % info)

        # Recover the desired Hessian (local part)
        hnum = self._inv_vech0(hnumv, mask)
        if self.verbosity > 2:
            tend = time.time()
            err = np.linalg.norm(g - np.matmul(hnum, displdir))
            print("Successful termination of _genLocalHessian, time = %.2f sec" % (tend - tstart))  # type: ignore
            if self.verbosity > 5:
                print('Local part of the Hessian:')
                with np.printoptions(threshold=10000, edgeitems=50):
                    print(hnum)
            print("Error norm of the predicted gradient: %.2e" % err)

        return hnum

    def _LRLoop(self, g_in: np.ndarray, hnum: np.ndarray, d_in: np.ndarray):
        """
        Given gradients g, approximate Hessian hnum and the displacement directions
        along which the gradients were calculated (displdir), correct hnum using a
        symmetric, numerically low rank correction so that, if possible, g=hnum*displdir.
        If this is not possible, a warning will be printed.
        Note: low-frequency modes will receive larger weights
        """
        # Weight the displacement directions and gradients, so that small gradients
        # (corresponding to low-frequency modes) receive larger weights
        g:np.ndarray = np.zeros(g_in.shape)
        displdir:np.ndarray = np.zeros(d_in.shape)
        for i in range(g.shape[1]):
            norm_gi = max(np.linalg.norm(g[:, i]), self.mingrad_LR)
            g[:, i] = self.mingrad_LR / norm_gi * g_in[:, i]
            displdir[:, i] = self.mingrad_LR / norm_gi * d_in[:, i]

        dampfac = 1.0
        err0 = np.inf
        norm_g = np.linalg.norm(g)
        for it in range(self.maxiter_LR):
            resid = g - np.matmul(hnum, displdir)
            err = np.linalg.norm(resid)
            if err < self.thresh_LR:
                break
            elif abs(err - err0) < self.thresh_LR * err0:
                print("The gradients cannot be exactly reproduced by a symmetric Hessian.")
                break
            elif err > err0 and err > norm_g:  # iterations diverge
                dampfac *= 0.5
                if self.verbosity > 1:
                    print("Warning: error too large, damping the correction by a factor of %.2e" % dampfac)
            if self.verbosity > 4:
                print("Iter %3d error %.2e" % (it, err))
            hcorr = np.matmul(resid, displdir.T)
            hcorr = (hcorr + hcorr.T) / 2.0
            hnum += dampfac * hcorr
            err0 = err
        return hnum, err # pyright: ignore[reportPossiblyUnboundVariable]

    def _genODLRHessian(
        self,
        distmat: np.ndarray,
        displdir: np.ndarray,
        g: np.ndarray,
        dmax: float,
    ) -> np.ndarray:
        """
        Given the distance matrix, a list of displacement directions, and the gradients
        along these displacement directions (divided by the step length), recover the
        Hessian, assuming that the latter has the Off-Diagonal Low Rank (ODLR) property.
        """

        if self.verbosity > 2:
            print('Enter _genODLRHessian')
            tstart = time.time()

        # First do the local part
        hnum = self._genLocalHessian(distmat, displdir, g, dmax)

        # The low rank part
        hnum, err = self._LRLoop(g, hnum, displdir)

        if self.verbosity > 2:
            tend = time.time()
            print("Successful termination of _genODLRHessian, time = %.2f sec" % (tend - tstart))  # type: ignore
            print("Error norm of the predicted gradient: %.2e" % err)  # type: ignore

        return hnum

    def O1NumHess(
        self,
        core: int = 0,
        delta: float = 1e-6,
        total_cores: Union[int, None] = None,
        task_name: str = "O1NumHess",
        if_exists: str = "overwrite",
        keep_log: bool = False,
        dmax: float = 1.0,
        distmat: np.ndarray = np.zeros([0,0]),
        H0: np.ndarray = np.zeros([0,0]),
        displdir: np.ndarray = np.zeros([0,0]), # pyright: ignore[reportRedeclaration]
        g: np.ndarray = np.zeros([0,0]),
        g0: np.ndarray = np.zeros(0),
        doublesided: np.ndarray = np.zeros(0, dtype=bool),
        gen_new_displdir: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        The O1NumHess algorithm.
        Input:  core        (number of parallel threads per gradient calculation)
                delta       (finite difference step length)
                total_cores (total number of parallel threads)
                distmat     ("distance" between the entries. Default is: the distance between
                             entry i and entry j is |i-j|)
                dmax        (a parameter controlling the accuracy. Increasing dmax increases
                             the number of gradients, but also increases the accuracy. Sensible
                             range is 0.0~2.0)
                H0          (initial guess Hessian, used for generating the displacement
                             directions. Although a default is given, it is probably a bad choice.)
                displdir    (displacement directions, specified by the user, that need to be
                             included in the list of displacement directions, for example because
                             the gradients along these directions are known beforehand and do
                             not need to be calculated)
                g           (g[:,i] is the known gradient along the displacement direction of
                             displdir[:,i]. The second dimension of g can be smaller than that
                             of displdir. Note that g requires the knowledge of delta)
                g0          (the gradient at unperturbed x. Optional)
                doublesided (if doublesided[i]==True, the i-th displacement need to be done
                             using double sided differentiation, else with single sided
                             differentiation. This included displacement directions where the
                             gradient "g" has been given)
                gen_new_displdir (whether to generate new displacement directions based on distmat.
                                  If False, only use the user-provided displdir)
                task_name   (checkpoint task name)
                keep_log     (whether to keep the task log folder)
        Output: hessian     (the calculated Hessian)
                displdir    (the updated displacement directions)
                gout        (the gradient derivatives along the displacement directions.
                             It includes the user-specified gradients, i.e. g)
        """
        if self.verbosity > 0:
            print("Start O1NumHess run...")

        N: int = self.x.size

        # Default values
        if distmat.size == 0:
            distmat = abs(np.mgrid[N, N][0] - np.mgrid[N, N][1]) # pyright: ignore[reportArgumentType]
        if H0.size == 0:
            H0 = np.eye(N)
        if displdir.size == 0:
            displdir = np.zeros([N, 0])
        if g.size == 0:
            g = np.zeros([N, 0])
        if g0.size == 0:
            # Calculate the gradient at the unperturbed x.
            # We parallelize this calculation using all available cores.
            # The calculation has index 2*N, to avoid clashing with other displacement directions
            g0 = self.grad_func(self.x, 2 * N, total_cores, **self.kwargs)

        # Orthonormalize the input displdir. if there is any
        Ndispl0: int = displdir.shape[1]
        for i in range(displdir.shape[1]):
            if i >= Ndispl0:
                break
            n = np.linalg.norm(displdir[:, i])
            if n == 0:
                raise ZeroDivisionError("Displacement direction %d is a zero vector" % i)
            displdir[:, i] /= n
            for j in range(i):
                displdir[:, i] -= np.dot(displdir[:, i], displdir[:, j]) * displdir[:, j]
            n = np.linalg.norm(displdir[:, i])
            if n == 0:  # displacement direction i is redundant
                # move forward
                # This will make displdir[:,-1] identical to displdir[:,-2]
                displdir[:, i:-1] = displdir[:, i + 1 :]
                Ndispl0 -= 1
            else:
                displdir[:, i] /= n

        if self.verbosity > 1:
            print("%d displacement directions given on input" % Ndispl0)
        if gen_new_displdir:
            # Get the neighbors of each entry
            nblist = self._neighborList(distmat, dmax)

            # Generate displacement directions
            displdir = self._gen_displdir(nblist, H0, displdir)
            if self.verbosity > 1:
                print("%d displacement directions generated" % (displdir.shape[1] - Ndispl0))
                print("Total number of displacement directions: %d" % displdir.shape[1])

        Ndispl: int = displdir.shape[1]
        Ng: int = g.shape[1]
        for i in range(Ndispl):
            # fix sign (to make the results reproducible)
            for j in range(N):
                # Because all displacement directions are normalized, it is guaranteed
                # that at least one j satisfies the following
                if abs(displdir[j, i]) > 0.5 / math.sqrt(N):
                    if displdir[j, i] < 0:
                        displdir[:, i] *= -1.0
                        if i < Ng:
                            g[:, i] *= -1.0
                    break

        if gen_new_displdir:
            if self.verbosity > 5:
                print("Displacement directions:")
                with np.printoptions(threshold=10000, edgeitems=50):
                    print(displdir)

        # Prepare the displacement vectors
        # First, count the number of displacement vectors, considering:
        # (1) Along some directions we need to do double-sided differentiation
        # (2) For some displacement directions, the corresponding gradients have already
        #     been given in g
        Ngrad: int = Ndispl - Ng + np.sum(doublesided[Ng:Ndispl])
        if self.verbosity > 1:
            print("%d gradients will be calculated" % Ngrad)

        # Make the largest absolute element of the displacements equal to delta.
        # This gives numerically more stable results than making the norms of
        # the displacements equal to delta
        max_displdir: np.ndarray = np.zeros(Ndispl - Ng)
        for i in range(Ndispl - Ng):
            max_displdir[i] = np.max(np.abs(displdir[:, i + Ng]))

        x_with_delta: np.ndarray = np.zeros([Ngrad, N])
        for i in range(Ndispl - Ng):
            x_with_delta[i, :] = self.x + delta / max_displdir[i] * displdir[:, i + Ng]
        j: int = Ndispl - Ng
        for i in range(Ndispl - Ng):
            if doublesided[i + Ng]:
                x_with_delta[j, :] = self.x - delta / max_displdir[i] * displdir[:, i + Ng]
                j += 1

        # ========== Update task configuration (for _parallel_execute)
        task_config = self._init_task_config()
        task_config.update({
            "task_name": task_name,
            "method": "O1NumHess",
            "delta": delta,
            "core": core,
            "total_cores": total_cores,
            "total_tasks": len(x_with_delta),
            "first_x_size": N,
            # start_time set by _parallel_execute
        })

        # ========== Check task mode
        result = self._deal_task_mode(task_name, task_config, if_exists)
        if isinstance(result, np.ndarray):
            # TODO verbose
            displdir: np.ndarray = np.load(self._getTaskDir(task_name) / "displdir.npy")
            gout: np.ndarray = np.load(self._getTaskDir(task_name) / "gout.npy")
            return result, displdir, gout

        # ========== Calculate gradients in parallel
        if self.verbosity > 1:
            print("Start gradient calculations...")
        grad_with_delta, task_config = self._parallel_execute(
            x_with_delta,
            total_cores=total_cores,
            core=core,
            task_name=task_name,
            task_config=task_config
        )
        if self.verbosity > 1:
            print("Gradient calculations finished")
            if self.verbosity > 5:
                print("Raw gradients:")
                with np.printoptions(threshold=10000, edgeitems=50):
                    print(grad_with_delta)

        # ========== Calculate Hessian matrix
        # Divide the step length, taking special care of double-sided displacement directions
        gout: np.ndarray = np.zeros([N, Ndispl])
        gout[:, 0:Ng] = g
        j: int = Ndispl - Ng
        for i in range(Ng, Ndispl):
            if doublesided[i]:
                gout[:, i] = (grad_with_delta[i - Ng] - grad_with_delta[j]) / (2.0 * delta) * max_displdir[i - Ng]
                j += 1
            else:
                gout[:, i] = (grad_with_delta[i - Ng] - g0) / delta * max_displdir[i - Ng]
        if self.verbosity > 5:
            print("Gradient derivatives:")
            with np.printoptions(threshold=10000, edgeitems=50):
                print(gout)

        # Extract the Hessian - the essence of the O1NumHess algorithm!
        hessian = self._genODLRHessian(distmat, displdir, gout, dmax)

        # ========== Save complete result
        task_dir = self._getTaskDir(task_name)
        self._save2npy(hessian, task_dir, "hessian.npy")
        self._save2npy(displdir, task_dir, "displdir.npy")
        self._save2npy(gout, task_dir, "gout.npy")
        task_config.update({
            "end_time": datetime.now().isoformat(),
            "completed_tasks": len(grad_with_delta),
            "status": self.task_status["completed"],
            "hessian": hessian.tolist(),
            "displdir": displdir.tolist(),
            "gout": gout.tolist(),
        })
        self._save2json(task_config, task_dir, self.task_config_json_name)

        # ========== Delete task folder
        if not keep_log:
            self.deleteTaskDir(task_name)

        # ========== Return Hessian
        return hessian, displdir, gout

    def _singleSide(self, delta: float = 1e-6) -> np.ndarray:
        r"""
        $$H_{ij}\approx\frac{g_{j}(x_{1},...,x_{i}+\Delta x,...,x_{n})-g_{j}(x_{1},...,x_{i},...,x_{n})}{\Delta x}$$

        H_i = ( g(..., x_i+Δx, ...) - g(..., x_i, ...) ) / delta x

        TODO Non-multithreaded version, kept for testing before completion
        """
        org = self.grad_func(self.x, 0, **self.kwargs)  # g(..., x_i, ...)
        delta_g = []  # delta_g = g(..., x_i+Δx, ...) - g(..., x_i, ...)
        for i in range(len(self.x)):
            delta_forward = self.x.copy()
            delta_forward[i] += delta
            forward = self.grad_func(delta_forward, 0, **self.kwargs)
            delta_g.append(forward - org)
        hessian = np.vstack(delta_g) / delta  # type: ignore

        return hessian

    def _doubleSide(self, delta: float = 1e-6) -> np.ndarray:
        r"""
        $$H_{ij}\approx\frac{g_j(x_1,...,x_i+\Delta x,...,x_n)-g_j(x_1,...,x_i-\Delta x,...,x_n)}{2\Delta x}$$

        H_i = ( g(..., x_i+Δx, ...) - g(..., x_i-Δx, ...) ) / 2 delta x

        TODO Non-multithreaded version, kept for testing before completion
        """
        delta_g = []  # delta_g = g(..., x_i+Δx, ...) - g(..., x_i-Δx, ...)
        for i in range(len(self.x)):
            delta_forward = self.x.copy()
            delta_forward[i] += delta
            delta_backward = self.x.copy()
            delta_backward[i] -= delta
            forward = self.grad_func(delta_forward, 0, **self.kwargs)
            backward = self.grad_func(delta_backward, 0, **self.kwargs)
            delta_g.append(forward - backward)
        hessian = np.vstack(delta_g) / (2 * delta)  # type: ignore

        return hessian
