"""AWS Lambda entry point: wraps the FastAPI app so Lambda Function URL requests reach it."""
from mangum import Mangum

from predict import app

handler = Mangum(app, lifespan="off")
