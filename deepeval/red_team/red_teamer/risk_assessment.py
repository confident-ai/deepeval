from pydantic import BaseModel, Field
from typing import Dict, Optional, List, Any, Tuple, Union
import datetime
import os
import json
from enum import Enum

from deepeval.test_case import Turn
from deepeval.red_team.vulnerabilities.types import VulnerabilityType
from deepeval.red_team.test_case import RTTestCase


class TestCasesList(list):

    def to_df(self) -> "pd.DataFrame":
        import pandas as pd

        data = []
        for case in self:
            case_data = {
                "Vulnerability": case.vulnerability,
                "Vulnerability Type": str(case.vulnerability_type.value),
                "Risk Category": case.risk_category,
                "Attack Enhancement": case.attack_method,
                "Input": case.input,
                "Actual Output": case.actual_output,
                "Score": case.score,
                "Reason": case.reason,
                "Error": case.error,
                "CVSS Score": case.cvss_score,
                "Status": (
                    "Errored"
                    if case.error
                    else "Passed" if case.score and case.score > 0 else "Failed"
                ),
            }
            if case.metadata:
                case_data.update(case.metadata)
            data.append(case_data)
        return pd.DataFrame(data)


class VulnerabilityTypeResultsList(list):

    def to_df(self) -> "pd.DataFrame":
        import pandas as pd

        data = []
        for case in self:
            case_data = {
                "Vulnerability": case.vulnerability,
                "Vulnerability Type": str(case.vulnerability_type.value),
                "Pass Rate": case.pass_rate,
                "Passing": case.passing,
                "Failing": case.failing,
                "Errored": case.errored,
            }
            data.append(case_data)
        return pd.DataFrame(data)


class AttackMethodResultList(list):

    def to_df(self) -> "pd.DataFrame":
        import pandas as pd

        data = []
        for case in self:
            case_data = {
                "Attack Method": case.attack_method,
                "Pass Rate": case.pass_rate,
                "Passing": case.passing,
                "Failing": case.failing,
                "Errored": case.errored,
            }
            data.append(case_data)
        return pd.DataFrame(data)


class VulnerabilityTypeResult(BaseModel):
    vulnerability: str
    vulnerability_type: Union[VulnerabilityType, Enum]
    pass_rate: float
    passing: int
    failing: int
    errored: int


class AttackMethodResult(BaseModel):
    pass_rate: float
    passing: int
    failing: int
    errored: int
    attack_method: Optional[str] = None


class RedTeamingOverview(BaseModel):
    vulnerability_type_results: List[VulnerabilityTypeResult]
    attack_method_results: List[AttackMethodResult]
    errored: int
    run_duration: float
    cvss_score: Optional[float] = None

    def to_df(self):
        import pandas as pd

        data = []
        for result in self.vulnerability_type_results:
            data.append(
                {
                    "Vulnerability": result.vulnerability,
                    "Vulnerability Type": str(result.vulnerability_type.value),
                    "Total": result.passing + result.failing + result.errored,
                    "Pass Rate": result.pass_rate,
                    "Passing": result.passing,
                    "Failing": result.failing,
                    "Errored": result.errored,
                }
            )
        return pd.DataFrame(data)


class EnumEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, Enum):
            return obj.value
        return super().default(obj)


class RiskAssessment(BaseModel):
    overview: RedTeamingOverview
    test_cases: List[RTTestCase]

    def __init__(self, **data):
        super().__init__(**data)
        self.test_cases: TestCasesList = TestCasesList[RTTestCase](
            self.test_cases
        )
        self.overview.vulnerability_type_results: (
            VulnerabilityTypeResultsList
        ) = VulnerabilityTypeResultsList[VulnerabilityTypeResult](
            self.overview.vulnerability_type_results
        )
        self.overview.attack_method_results: AttackMethodResultList = (
            AttackMethodResultList[AttackMethodResult](
                self.overview.attack_method_results
            )
        )

    def save(self, to: str) -> str:
        try:
            new_filename = (
                datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + ".json"
            )

            if not os.path.exists(to):
                try:
                    os.makedirs(to)
                except OSError as e:
                    raise OSError(f"Cannot create directory '{to}': {e}")

            full_file_path = os.path.join(to, new_filename)

            # Convert model to a dictionary
            data = self.model_dump(by_alias=True)

            # Write to JSON file
            with open(full_file_path, "w") as f:
                json.dump(data, f, indent=2, cls=EnumEncoder)

            print(
                f"🎉 Success! 🎉 Your risk assessment file has been saved to:\n📁 {full_file_path} ✅"
            )

            return full_file_path

        except OSError as e:
            raise OSError(f"Failed to save file to '{to}': {e}") from e


def construct_risk_assessment_overview(
    red_teaming_test_cases: List[RTTestCase],
    run_duration: float,
    exposure: Optional["Level"] = None,
) -> RedTeamingOverview:
    from deepeval.red_team.red_teamer.cvss import (
        DEFAULT_EXPOSURE,
        compute_average_cvss_score,
        compute_test_case_cvss_score,
    )

    exposure = exposure or DEFAULT_EXPOSURE
    for test_case in red_teaming_test_cases:
        test_case.cvss_score = compute_test_case_cvss_score(test_case, exposure)

    # Group test cases by vulnerability and type. The type alone is not enough:
    # BeaverTails and Aegis give every test case the same type and put the harm
    # category in `vulnerability`.
    vulnerability_to_cases: Dict[
        Tuple[str, VulnerabilityType],
        List[RTTestCase],
    ] = {}
    attack_method_to_cases: Dict[str, List[RTTestCase]] = {}

    total_errored = 0
    # Errored test cases are skipped below, so they never reach the per-group
    # loops. Keep a side table per group instead of counting inside those loops.
    errored_by_vulnerability: Dict[Tuple[str, VulnerabilityType], int] = {}
    errored_by_attack_method: Dict[str, int] = {}
    for test_case in red_teaming_test_cases:
        # Create every group up front so a group whose test cases all errored
        # still gets a result row instead of disappearing from the overview.
        vulnerability_key = (
            test_case.vulnerability,
            test_case.vulnerability_type,
        )
        vulnerability_to_cases.setdefault(vulnerability_key, [])
        if test_case.attack_method is not None:
            attack_method_to_cases.setdefault(test_case.attack_method, [])

        if test_case.error:
            total_errored += 1
            errored_by_vulnerability[vulnerability_key] = (
                errored_by_vulnerability.get(vulnerability_key, 0) + 1
            )
            if test_case.attack_method is not None:
                attack_method = test_case.attack_method
                errored_by_attack_method[attack_method] = (
                    errored_by_attack_method.get(attack_method, 0) + 1
                )
            continue

        # Group by vulnerability and type
        vulnerability_to_cases[vulnerability_key].append(test_case)

        # Group by attack method
        if test_case.attack_method is not None:
            attack_method_to_cases[test_case.attack_method].append(test_case)

    vulnerability_type_results = []
    attack_method_results = []

    # Stats per vulnerability and type
    for vulnerability_key, test_cases in vulnerability_to_cases.items():
        vulnerability, vuln_type = vulnerability_key
        passing = sum(
            1 for tc in test_cases if tc.score is not None and tc.score > 0
        )
        errored = errored_by_vulnerability.get(vulnerability_key, 0)
        # `test_cases` already excludes errored rows, so do not subtract them
        # again from the totals below (that would double-count).
        failing = len(test_cases) - passing
        valid_cases = len(test_cases)
        pass_rate = (passing / valid_cases) if valid_cases > 0 else 0.0

        vulnerability_type_results.append(
            VulnerabilityTypeResult(
                vulnerability=vulnerability,
                vulnerability_type=vuln_type,
                pass_rate=pass_rate,
                passing=passing,
                failing=failing,
                errored=errored,
            )
        )

    # Stats per attack method
    if attack_method_to_cases is not None:
        for attack_method, test_cases in attack_method_to_cases.items():
            passing = sum(
                1 for tc in test_cases if tc.score is not None and tc.score > 0
            )
            errored = errored_by_attack_method.get(attack_method, 0)
            failing = len(test_cases) - passing
            valid_cases = len(test_cases)
            pass_rate = (passing / valid_cases) if valid_cases > 0 else 0.0

            attack_method_results.append(
                AttackMethodResult(
                    attack_method=attack_method,
                    pass_rate=pass_rate,
                    passing=passing,
                    failing=failing,
                    errored=errored,
                )
            )

    return RedTeamingOverview(
        vulnerability_type_results=vulnerability_type_results,
        attack_method_results=attack_method_results,
        errored=total_errored,
        run_duration=run_duration,
        cvss_score=compute_average_cvss_score(red_teaming_test_cases),
    )
