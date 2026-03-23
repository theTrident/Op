from base import Kernel
from utility import CustomConfig


class CustomKernel(Kernel):

    def __init__(self, name: str) -> None:
        super().__init__(name)

    def construct(self, code: str):
        self.code = code

    def lowering(self):
        self.config = CustomConfig(self.name, self.code, self.wbarrier)
        return [self.config]
