"""Groq client, with retries and readable errors."""
import math
import time
from collections.abc import Callable

from groq import (
    APIConnectionError, APIStatusError, AuthenticationError, BadRequestError,
    Groq, InternalServerError, PermissionDeniedError, RateLimitError,
)

from core.models import AppError

RETRIES = 3  # for network and server errors
MAX_WAIT = 120  # seconds, for one rate-limit wait
MAX_TOTAL_WAIT = 300  # seconds, for all rate-limit waits in one request


def make_client(api_key: str) -> Groq:
    return Groq(api_key=api_key, max_retries=0, timeout=180)  # call() does the retrying


def call(request: Callable, on_wait: Callable[[float], None] = lambda seconds: None):
    """Run a Groq request. BadRequestError is left for the caller to handle."""
    failures, waited = 0, 0.0
    while True:
        try:
            return request()
        except (AuthenticationError, PermissionDeniedError):
            raise AppError("Groq rejected the API key. Check GROQ_API_KEY in the app's secrets.") from None
        except BadRequestError:
            raise
        except RateLimitError as error:
            # Groq's limit is per minute, so several short waits in a row are normal.
            wait = (_retry_after(error) or 10) + 1
            waited += wait
            if wait > MAX_WAIT or waited > MAX_TOTAL_WAIT:
                minutes = math.ceil(wait / 60)
                raise AppError(f"Groq's usage limit is reached. Try again in about {minutes} min.") from None
        except (APIConnectionError, InternalServerError):
            failures += 1
            wait = 2 ** failures
            if failures > RETRIES:
                raise AppError("Can't reach Groq right now. Please try again in a few minutes.") from None
        except APIStatusError as error:
            raise AppError(f"Groq refused the request (error {error.status_code}).") from None
        on_wait(wait)
        time.sleep(wait)


def _retry_after(error: RateLimitError) -> float | None:
    try:
        return float(error.response.headers["retry-after"])
    except (KeyError, ValueError):
        return None
