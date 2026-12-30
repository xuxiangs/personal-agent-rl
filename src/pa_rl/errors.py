class ToolError(Exception):
    pass


class ToolTimeout(Exception):
    def __init__(self, message: str, *, outcome_unknown: bool = True):
        super().__init__(message)
        self.outcome_unknown = outcome_unknown
