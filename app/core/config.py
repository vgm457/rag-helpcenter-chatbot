from pathlib import Path

from pydantic import BaseModel


class Settings(BaseModel):
    data_raw_dir: Path = Path("data/raw")
    data_processed_dir: Path = Path("data/processed")


settings = Settings()
