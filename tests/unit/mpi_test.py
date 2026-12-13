import gc
import time
import traceback
import unittest
from types import TracebackType
from unittest.runner import TextTestResult
from unittest.signals import registerResult

import numpy
from mpi4py import MPI

import wx_factory.wx_mpi
from tests.unit.wx_test import WxTestCase, WxTestResult


def run_test_on_x_process(test: unittest.TestCase, x: int = 0, optional: bool = False) -> MPI.Comm:
    """
    Make the test run on `x` processes

    :param test: Test that want to restrict the number of processes
    :param x: Required number of processes, 0 for no restriction
    :return: The new communicator to be used for the tests
    """
    if x == 0:
        return MPI.COMM_WORLD

    if x > MPI.COMM_WORLD.size:
        if MPI.COMM_WORLD.rank == 0 and not optional:
            test.fail("Not enough process to run this test")
        else:
            test.skipTest(f"Not enough processes to run this test [optional={optional}]")

    is_needed = MPI.COMM_WORLD.rank < x
    comm = MPI.COMM_WORLD.Split(0 if is_needed else 1)

    if not is_needed:
        comm.Disconnect()
        test.skipTest("This process is not needed for this test")

    return comm


class MpiTestCase(WxTestCase):
    def __init__(self, num_procs: int, methodName: str = "runTest", device_name: str = "cpu", optional: bool = False):
        super().__init__(methodName, device_name)
        self.num_procs = num_procs
        self.optional = optional

    def __str__(self):
        return super().__str__() + f".{self.num_procs}"

    def setUp(self):
        self.comm = run_test_on_x_process(self, self.num_procs, self.optional)
        super().setUp()


class MpiTestResult(WxTestResult):
    """
    Custom result accumulator: see addCorrectResult.
    """

    _SUCCESS = 0
    _ERROR = 1
    _FAILURE = 2
    _SKIP = 3
    _UNEXPECTED_SUCCESS = 4

    def __init__(self, stream, descriptions: str, verbosity: int) -> None:
        super().__init__(stream, descriptions, verbosity)
        self.extra_errors = []

    def startTest(self, test: unittest.TestCase) -> None:
        # Objects of the previous test are freed here on every rank. Left to the collector, a
        # Context would leave inference mode at a different moment on each rank, during a test.
        gc.collect()
        super().startTest(test)
        self.rank = MPI.COMM_WORLD.rank
        self.verbose = True if self.rank == 0 else False

    def addSuccess(self, test: unittest.TestCase) -> None:
        self.addCorrectResult(test, MpiTestResult._SUCCESS)

    def addSkip(self, test: unittest.TestCase, reason: str) -> None:
        self.addCorrectResult(test, MpiTestResult._SKIP, reason=reason)

    def addError(
        self,
        test: unittest.TestCase,
        err: tuple[type[BaseException], BaseException, TracebackType] | tuple[None, None, None],
    ) -> None:
        self.addCorrectResult(test, MpiTestResult._ERROR, err=err)

    def addFailure(
        self,
        test: unittest.TestCase,
        err: tuple[type[BaseException], BaseException, TracebackType] | tuple[None, None, None],
    ) -> None:
        self.addCorrectResult(test, MpiTestResult._FAILURE, err=err)

    def addExpectedFailure(self, test, err):
        self.addCorrectResult(test, MpiTestResult._SUCCESS, err=err)

    def addUnexpectedSuccess(self, test):
        self.addCorrectResult(test, MpiTestResult._UNEXPECTED_SUCCESS)

    def addCorrectResult(self, test: unittest.TestCase, result: int, **kwargs) -> None:
        """
        All MPI processes will register the same result:
            - If any process has an error -> Error
            - else if any process has a failure -> Failure
            - else if any process has an unexpected success -> Unexpected success
            - else if allll processes have skipped -> Skip
            - otherwise it's a success!
        """

        err = (None, None, None)
        reason = ""
        if "err" in kwargs:
            err = kwargs["err"]
        if "reason" in kwargs:
            reason = kwargs["reason"]

        if isinstance(err[2], TracebackType):
            err_buffer = err[:2] + (traceback.format_tb(err[2]),)
        else:
            err_buffer = err

        all_results = numpy.array(MPI.COMM_WORLD.allgather(result))
        all_errors = MPI.COMM_WORLD.gather(err_buffer, root=0)

        if all_errors is not None:
            different_types = [all_errors[0][0]]
            for i, e in enumerate(all_errors[1:]):
                if e[0] is not None and not issubclass(e[0], wx_factory.wx_mpi._Skip) and e[0] not in different_types:
                    different_types.append(e[0])
                    self.extra_errors.append(e)

        if numpy.any(all_results == MpiTestResult._ERROR):
            super().addError(test, err)
        elif numpy.any(all_results == MpiTestResult._FAILURE):
            super().addFailure(test, err)
        elif numpy.any(all_results == MpiTestResult._UNEXPECTED_SUCCESS):
            super().addUnexpectedSuccess(test)
        elif numpy.all(all_results == MpiTestResult._SKIP):
            super().addSkip(test, reason)
        else:
            super().addSuccess(test)

        # if self.rank == 0:
        #     self.stream.writeln("STATUS")
        #     # self.stream.flush()

    def printErrors(self) -> None:
        super().printErrors()
        if len(self.extra_errors) > 0:
            self.stream.writeln(self.separator2)
            self.stream.writeln("Errors from other ranks:")
            for e in self.extra_errors:
                self.stream.writeln(f"{''.join(e[2])}\n{e[1]}")


class MpiRunner(unittest.TextTestRunner):
    """
    Partial reimplementation of the default TextTestRunner class of unittest to add MPI support
    """

    def run(self, test: unittest.TestSuite | unittest.TestCase) -> TextTestResult:
        result = MpiTestResult(self.stream, self.descriptions, self.verbosity)
        registerResult(result)
        result.failfast = self.failfast
        result.buffer = self.buffer
        result.tb_locals = self.tb_locals

        # The actual tests are run there
        start_time = time.perf_counter()
        result.startTestRun()
        try:
            test(result)
        finally:
            result.stopTestRun()
        stop_time = time.perf_counter()

        time_taken = stop_time - start_time

        num_run = result.testsRun - len(result.skipped)
        final_time = MPI.COMM_WORLD.reduce(time_taken, MPI.MAX, 0)

        if MPI.COMM_WORLD.rank == 0:
            result.printErrors()

            # Print failed and skipped tests, if any
            if len(result.skipped) > 0:
                skipped_tests = "\n  ".join([f"{r[0]}" for r in result.skipped])
                self.stream.writeln(f"\nskipped test(s): \n  {skipped_tests}")

            if len(result.errors) + len(result.failures) + len(result.unexpectedSuccesses) > 0:
                failed_tests = "\n  ".join(
                    [f"{r[0]}" for r in result.errors + result.failures] + [f"{r}" for r in result.unexpectedSuccesses]
                )
                self.stream.writeln(f"\nfailed test(s): \n  {failed_tests}")

            # Print timing
            self.stream.writeln(f"\nRan {num_run} test{'s' if num_run > 1 else ''} in {final_time:.3f}s")

        return result
