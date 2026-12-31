
import os
import tempfile
import traceback
from pathlib import Path

import uvicorn
import nest_asyncio

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from backend import run_travel_agent, resume_travel_agent
from rag_agent import ask_documents
from rag_pipeline import ingest_document

nest_asyncio.apply()

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(
    title="TripMate AI",
    description=(
        "LangGraph Multi-Agent Travel Planner with Supervisor, Guardrails, "
        "Human-in-the-Loop, and Hybrid RAG"
    ),
    version="2.2.0",
)


# =====================================
# STATIC AND TEMPLATE CONFIGURATION
# =====================================

app.mount(
    "/static",
    StaticFiles(directory=str(BASE_DIR / "static")),
    name="static",
)

templates = Jinja2Templates(
    directory=str(BASE_DIR / "templates")
)


# =====================================
# REQUEST MODELS
# =====================================

class TravelRequest(BaseModel):

    message: str = Field(
        min_length=1
    )

    thread_id: str | None = None


class ApprovalRequest(BaseModel):

    thread_id: str = Field(
        min_length=1
    )

    approved: bool
    feedback: str = ""


class Question(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=2000
    )


# =====================================
# CONFIGURATION
# =====================================

MAX_UPLOAD_BYTES = 10 * 1024 * 1024

ALLOWED_EXTENSIONS = {
    ".pdf"
}


# =====================================
# HOME PAGE
# =====================================

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )


# =====================================
# TRAVEL MULTI-AGENT API
# =====================================

@app.post("/api/travel")
async def travel_planner(request_data: TravelRequest):

    try:

        user_message = request_data.message.strip()

        if not user_message:

            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error": "Message cannot be empty."
                }
            )

        result = run_travel_agent(
            user_input=user_message,
            thread_id=request_data.thread_id
        )

        return JSONResponse(
            content={
                "success": True,
                **result
            }
        )

    except Exception as exc:

        print("TRAVEL ERROR:", exc)
        traceback.print_exc()

        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": str(exc)
            }
        )


# =====================================
# HUMAN-IN-THE-LOOP APPROVAL API
# =====================================

@app.post("/api/travel/approve")
async def approve_travel_plan(
    request_data: ApprovalRequest
):

    try:

        if (
            not request_data.approved
            and not request_data.feedback.strip()
        ):

            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error": (
                        "Please provide revision feedback "
                        "when rejecting the draft."
                    )
                }
            )

        result = resume_travel_agent(
            thread_id=request_data.thread_id,
            approved=request_data.approved,
            feedback=request_data.feedback
        )

        return JSONResponse(
            content={
                "success": True,
                **result
            }
        )

    except Exception as exc:

        print("APPROVAL ERROR:", exc)
        traceback.print_exc()

        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": str(exc)
            }
        )


# =====================================
# RAG DOCUMENT UPLOAD API
# =====================================

@app.post("/api/rag/upload")
def upload_document(
    file: UploadFile = File(...)
):

    filename = Path(
        file.filename or "upload.pdf"
    ).name

    extension = Path(filename).suffix.lower()

    # Validate file extension
    if extension not in ALLOWED_EXTENSIONS:

        return JSONResponse(
            status_code=400,
            content={
                "success": False,
                "error": "Only PDF files are supported."
            }
        )

    temp_path = None

    try:

        # Read uploaded PDF
        data = file.file.read(
            MAX_UPLOAD_BYTES + 1
        )

        # Validate file size
        if len(data) > MAX_UPLOAD_BYTES:

            return JSONResponse(
                status_code=413,
                content={
                    "success": False,
                    "error": "File is over 10 MB."
                }
            )

        if not data:

            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error": "Uploaded PDF is empty."
                }
            )

        # =================================
        # Save PDF temporarily
        # =================================

        with tempfile.NamedTemporaryFile(
            suffix=".pdf",
            delete=False
        ) as temp_file:

            temp_file.write(data)

            temp_path = temp_file.name

        # =================================
        # Ingest document into Pinecone
        # =================================

        result = ingest_document(
            temp_path,
            source_name=filename
        )

        print(
            f"RAG ingestion successful: {filename}",
            flush=True
        )

        return JSONResponse(
            content={
                "success": True,
                **result
            }
        )

    except ValueError as exc:

        return JSONResponse(
            status_code=400,
            content={
                "success": False,
                "error": str(exc)
            }
        )

    except Exception as exc:

        print("RAG UPLOAD ERROR:", exc)
        traceback.print_exc()

        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": str(exc)
            }
        )

    finally:

        # Delete temporary PDF after indexing
        if temp_path and os.path.exists(temp_path):

            os.remove(temp_path)

        file.file.close()


# =====================================
# RAG QUESTION ANSWERING API
# =====================================

@app.post("/api/rag/ask")
def ask_document_question(
    request_data: Question
):

    try:

        question = request_data.question.strip()

        if not question:

            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error": "Question cannot be empty."
                }
            )

        # Call LangChain document agent
        answer = ask_documents(question)

        return JSONResponse(
            content={
                "success": True,
                "question": question,
                "answer": answer
            }
        )

    except ValueError as exc:

        return JSONResponse(
            status_code=400,
            content={
                "success": False,
                "error": str(exc)
            }
        )

    except Exception as exc:

        print("RAG QUESTION ERROR:", exc)
        traceback.print_exc()

        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": str(exc)
            }
        )


# =====================================
# HEALTH CHECK
# =====================================

@app.get("/health")
async def health_check():

    return {
        "status": "ok",
        "message": "TripMate AI API is running",

        "features": [
            "supervisor_agent",
            "input_guardrail",
            "human_in_the_loop",
            "flight_agent",
            "hotel_agent",
            "weather_agent",
            "budget_agent",
            "itinerary_agent",
            "hybrid_rag",
            "dense_retrieval",
            "sparse_retrieval",
            "reciprocal_rank_fusion",
            "bge_reranking",
            "document_question_answering"
        ]
    }


# =====================================
# FAVICON
# =====================================

@app.get("/favicon.ico")
async def favicon():

    return JSONResponse(
        content={}
    )


# =====================================
# RUN APPLICATION
# =====================================

if __name__ == "__main__":

    uvicorn.run(
        "app:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )
