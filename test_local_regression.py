"""Run local backend checks with 'python test_local_regression.py'."""

import hashlib
import io
import json
import os
from pathlib import Path
import secrets
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from contextlib import closing
import unittest
from unittest.mock import Mock, patch


class LocalRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.getenv("AU_BANK_REGRESSION_ROOT") != str(Path(__file__).resolve().parent):
            raise unittest.SkipTest("Use python test_local_regression.py to create an isolated workspace")
        from fastapi.testclient import TestClient
        import main

        cls.app = main
        cls.root = Path(main.BASE_OUTPUT_DIR) / main.AU_BANK_PROJECT
        cls.client = TestClient(main.app, client=("127.0.0.1", 50000))
        cls.addClassCleanup(cls.client.close)
        cls.addClassCleanup(main.conn.close)
        cls.admins = {}
        for number in (1, 2):
            token = secrets.token_hex(32)
            cls.admins[number] = {"Authorization": "Bearer " + token}
            os.environ[f"ADMIN_TOKEN_SHA256_{number}"] = hashlib.sha256(token.encode()).hexdigest()

    def test_route_inventory_and_admin_boundary(self):
        from fastapi.routing import APIRoute
        from fastapi.testclient import TestClient
        from critical_surface_guard import ADMIN_ROUTES, PUBLIC_ROUTES

        routes = {
            (method, route.path): route
            for route in self.app.app.routes if isinstance(route, APIRoute)
            for method in route.methods
        }
        self.assertEqual(set(routes), ADMIN_ROUTES | PUBLIC_ROUTES)
        for method, path in ADMIN_ROUTES:
            with self.subTest(method=method, path=path):
                self.assertIn(self.app.require_admin, [dep.call for dep in routes[method, path].dependant.dependencies])
                self.assertEqual(self.client.request(method, path).status_code, 401)
        for number, headers in self.admins.items():
            session = self.client.get("/admin/session", headers=headers)
            self.assertEqual(session.status_code, 200)
            self.assertEqual(session.json()["identity"], f"admin_{number}")
        self.assertEqual(self.client.get("/route-not-registered").status_code, 404)
        with TestClient(self.app.app, client=("192.0.2.20", 50000)) as remote:
            self.assertEqual(remote.get("/admin/session", headers=self.admins[1]).status_code, 403)
            self.assertEqual(remote.get("/suggestions", params={"q": "savings account"}).status_code, 200)

    def test_chat_scope_and_complaint_openers(self):
        from fastapi.testclient import TestClient

        cases = (
            ("Make me a coffee", "I can help with AU SFB questions"),
            ("make me my coffee", "I can help with AU SFB questions"),
            ("where is my coffee?", "I can help with AU SFB questions"),
            ("What happened? Get me a coffee", "I can help with AU SFB questions"),
            ("I have a complaint", "I’m sorry to hear something went wrong."),
        )
        with TestClient(self.app.app, client=("127.0.0.2", 50000)) as client, patch.object(
            self.app, "active_paths", side_effect=AssertionError("Unexpected retrieval")
        ):
            conversation_id = None
            for question, expected in cases:
                with self.subTest(question=question):
                    response = client.post("/chat", json={"query": question, "conversation_id": conversation_id})
                    self.assertEqual(response.status_code, 200)
                    self.assertIn(expected, response.json()["response"])
                    self.assertTrue(response.json()["conversation_id"])
                    self.assertEqual(response.json()["related_pages"], [])
                    if conversation_id:
                        self.assertEqual(response.json()["conversation_id"], conversation_id)
                    conversation_id = response.json()["conversation_id"]

    def test_direct_customer_journeys(self):
        from fastapi.testclient import TestClient

        cases = (
            ("How do I track my credit card application?", "Application Status", "track_credit_card_application"),
            ("How do I raise a complaint?", "complaint or feedback form", "raise_complaint"),
            ("Do you have job openings?", "AU SFB Careers", "view_careers"),
            ("Do your cards provide EMI options?", "Xpress EMI", "view_xpress_emi"),
            ("Tell me about personal loans", "unsecured", "apply_personal_loan"),
            ("Tell me about AU SFB Odfd", "Overdraft Against Fixed Deposit", "view_odfd_terms"),
            ("What is ONDC?", "Open Network for Digital Commerce", "view_ondc_guide"),
        )
        with TestClient(self.app.app, client=("127.0.0.3", 50000)) as client:
            with patch.object(self.app, "active_paths", side_effect=AssertionError("Unexpected retrieval")):
                for query, expected, cta in cases:
                    with self.subTest(query=query):
                        response = client.post("/chat", json={"query": query})
                        self.assertEqual(response.status_code, 200, response.text)
                        body = response.json()
                        self.assertIn(expected, body["response"])
                        self.assertTrue(body["sources"])
                        self.assertEqual(body["next_steps"][0]["action"], cta)

                response = client.post("/chat", json={"query": "How to apply for a Credit Card?"})
                self.assertEqual(response.status_code, 200, response.text)
                body = response.json()
                self.assertIn("New to AU SFB", body["response"])
                self.assertIn("Existing AU SFB customers", body["response"])
                self.assertNotIn("**", body["response"])

    def test_auro_identity(self):
        from fastapi.testclient import TestClient

        client = TestClient(self.app.app, client=("127.0.0.4", 50000))
        self.addCleanup(client.close)
        with (
            patch.object(self.app.os.path, "exists", return_value=True),
            patch.object(self.app, "load_session", return_value={"selected_chat_model": "openai/chatgpt"}),
            patch.object(self.app, "active_paths", return_value=(str(self.root), None)),
            patch.object(self.app, "conversational_social_reply", return_value="I’m ChatGPT, an AI assistant."),
        ):
            response = client.post("/chat", json={"query": "How are you?"})
            self.assertEqual(response.status_code, 200, response.text)
            body = response.json()
            self.assertEqual(body["response"], "I’m Auro, AU SFB’s virtual assistant.")

        with patch.object(self.app, "load_session", side_effect=AssertionError("Unexpected session load")):
            for question in ("Who are you?", "Name?"):
                response = client.post("/chat", json={
                    "query": question, "conversation_id": body["conversation_id"],
                })
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json()["response"], "I’m Auro, AU SFB’s virtual assistant.")
                self.assertEqual(response.json()["related_pages"], [])


    def test_related_cards_use_page_head(self):
        import httpx
        from contextlib import nullcontext
        from related_page_metadata import fetch_page_head

        url = "https://www.au.bank.in/interest-rates"
        html = """
        <html><head>
            <title>Interest &amp; Deposit Rates | AU SFB</title>
            <meta property="og:description" content="Social preview description">
            <meta name="description" content="Compare rates for savings accounts and deposits.">
        </head><body><h1>Body heading</h1></body></html>
        """
        response = httpx.Response(200, text=html, headers={"Content-Type": "text/html"})
        with patch("related_page_metadata.httpx.stream", return_value=nullcontext(response)) as stream:
            pages = self.app._related_page_descriptions([url])
            self.assertEqual(fetch_page_head(url), (
                "Interest & Deposit Rates | AU SFB", "Compare rates for savings accounts and deposits.",
            ))
            stream.assert_called_once()
            self.assertFalse(stream.call_args.kwargs["follow_redirects"])
        self.assertEqual(pages, [{
            "url": url,
            "title": "Interest & Deposit Rates | AU SFB",
            "description": "Compare rates for savings accounts and deposits.",
        }])

    def test_related_cards_prefer_uploaded_html_metadata(self):
        record = {
            "url": "https://www.au.bank.in/interest-rates",
            "category": "main",
            "product": ["fixed_deposit"],
            "summary": "Routing summary.",
            "page_title": "Interest Rates",
            "page_description": "Official rates for deposits and savings accounts.",
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metadata.json"
            path.write_text(json.dumps([record]), encoding="utf-8")
            with patch.object(self.app, "fetch_page_head", side_effect=AssertionError("Unexpected live fetch")):
                pages = self.app._related_page_descriptions([record["url"]], path)
        self.assertEqual(pages, [{
            "url": record["url"],
            "title": record["page_title"],
            "description": record["page_description"],
        }])

    def test_semantic_card_discovery_and_hinglish_followup(self):
        from customer_journeys import customer_journey
        from metadata_router import route_question_llm

        records = [
            {"url": "https://www.au.bank.in/personal-banking/personal-loan",
             "product": ["au_personal_loan"], "summary": "Personal loan"},
            {"url": "https://www.au.bank.in/personal-banking/credit-cards",
             "product": ["credit_card"], "summary": "Credit card catalog"},
        ]
        cards = "mujhe credit card k options bataiye"
        self.assertIsNone(customer_journey(cards, []))
        followup = "kon kon se documents chaiye honge?"
        with patch("inference.run_chat_model", side_effect=[
            json.dumps({"scope": "in_scope", "intent": "recommendation", "family": "card",
                        "search_query": "Explore available credit card options"}),
            json.dumps({"scope": "in_scope", "intent": "single", "followup": True,
                        "search_query": "Personal loan application documents"}),
        ]):
            discovery = route_question_llm(cards, records, {}, "gpt-6-luna")
            switched = route_question_llm("mujhe pl chaiye", records, discovery["state"], "gpt-6-luna")
            route = route_question_llm(followup, records, switched["state"], "gpt-6-luna")
        self.assertEqual(discovery["status"], "recommend")
        self.assertEqual(discovery["family"], "card")
        self.assertEqual(route["status"], "ready")
        self.assertEqual(route["products"], ["au_personal_loan"])
        self.assertEqual(route["search_query"], "Personal loan application documents")
        self.assertIn(followup, route["question"])
        self.assertEqual(self.app.detect_input_language(followup), "hi-Latn")

    def test_short_followup_keeps_selected_product(self):
        from customer_journeys import customer_journey
        from metadata_router import route_question_llm

        self.assertIsNone(customer_journey("How can I block my credit card?", ["credit_card"]))
        records = [{"url": "https://www.au.bank.in/personal-banking/personal-loan",
                    "product": ["au_personal_loan"], "summary": "Personal loan"}]
        with patch("inference.run_chat_model", side_effect=AssertionError("Unexpected classification")):
            route = route_question_llm("What about processing fees?", records, {
                "products": ["au_personal_loan"], "last_banking_question": "Tell me about personal loans",
            }, "gpt-6-luna")
        self.assertEqual(route["status"], "ready")
        self.assertEqual(route["products"], ["au_personal_loan"])
        self.assertIn("processing fees", route["question"])

    def test_unreadable_router_reply_offers_banking_topics(self):
        from metadata_router import route_question_llm

        with patch("inference.run_chat_model", return_value=""):
            route = route_question_llm("Can you help me?", [], chat_model="openai/chatgpt")
        self.assertEqual(route["status"], "clarify")
        self.assertIn("Which topic is your question about?", route["response"])

    def test_configuration_and_ingestion_limits(self):
        from model_allowlist import resolve_chat_model

        auth = self.admins[1]
        config = {
            "chat_model": "openai/chatgpt",
            "chatbot_title": "Fixture chatbot",
            "custom_prompt": "Fixture instruction.",
            "quick_questions": json.dumps(["How do I open an account?"]),
        }
        for invalid in ({"chat_model": "unsupported-model"}, {"top_k": "20"}):
            result = self.client.post("/select_chat_model", headers=auth, data=config | invalid)
            self.assertEqual(result.status_code, 422)
        result = self.client.post("/select_chat_model", headers=auth, data=config)
        self.assertEqual(result.status_code, 200)
        stored = self.app.load_session(self.root)
        self.assertEqual(stored["selected_chat_model"], config["chat_model"])
        self.assertEqual(resolve_chat_model(stored["selected_chat_model"]), ("openai", "gpt-6-luna"))
        for unpriced in ("gemini", "openai/gpt-oss-120b"):
            result = self.client.post("/select_chat_model", headers=auth, data=config | {"chat_model": unpriced})
            self.assertEqual(result.status_code, 422)
            self.assertIn("pricing", result.json()["detail"])
        self.assertEqual(self.app.load_session(self.root), stored)

        alternate = config | {"chat_model": "gemini"}
        pricing = json.loads(os.environ["MODEL_PRICING_JSON"])
        pricing["models/gemini-2.5-flash"] = {"input": -1, "output": 2}
        with patch.dict(os.environ, MODEL_PRICING_JSON=json.dumps(pricing)):
            self.assertEqual(self.client.post("/select_chat_model", headers=auth, data=alternate).status_code, 422)
        self.assertEqual(self.app.load_session(self.root), stored)
        pricing["models/gemini-2.5-flash"]["input"] = 1
        with patch.dict(os.environ, MODEL_PRICING_JSON=json.dumps(pricing)):
            self.assertEqual(self.client.post("/select_chat_model", headers=auth, data=alternate).status_code, 200)
        public = self.client.get("/get_config").json()
        self.assertEqual(public["chatbot_title"], config["chatbot_title"])
        self.assertEqual(public["quick_questions"], json.loads(config["quick_questions"]))
        self.assertNotIn("custom_prompt", public)

        inputs = {"chunk_size": "500", "chunk_overlap": "50"}
        for fields, expected in (
            ({"embedding_model": "unsupported-model"}, 422),
            ({"links": "https://www.au.bank.in/"}, 403),
            ({"project_name": "fixture-other-project"}, 403),
        ):
            result = self.client.post("/preprocess", headers=auth, data=inputs | fields)
            self.assertEqual(result.status_code, expected)
        self.assertEqual(self.client.post("/chat", json={"query": "a" * 9000}).status_code, 413)

    def stage_document(self, admin, body):
        from docx import Document

        upload = io.BytesIO()
        doc = Document()
        doc.add_paragraph(body)
        doc.save(upload)
        metadata = [{
            "url": "https://www.au.bank.in/account",
            "category": "main",
            "product": ["savings_account"],
            "summary": "Fixture savings-account information.",
        }]
        result = self.client.post(
            "/preprocess", headers=self.admins[admin],
            data={"chunk_size": "500", "chunk_overlap": "50"},
            files=[
                ("doc_files", ("fixture.docx", upload.getvalue(), "application/octet-stream")),
                ("metadata_file", ("metadata.json", json.dumps(metadata), "application/json")),
            ],
        )
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.json()["publication_status"], "awaiting_approval")
        return result.json()["release"]

    def test_knowledge_base_and_chat_workflow(self):
        from langchain_core.embeddings import FakeEmbeddings
        import preprocess
        from faiss_manager import active_paths, load_secure_faiss
        from kb_journal import DB_PATH, recent_publications
        from model_budget import BudgetConfigurationError, BudgetExceeded

        self.root.mkdir(exist_ok=True)
        config = self.client.post("/select_chat_model", headers=self.admins[1], data={"chat_model": "openai/chatgpt"})
        self.assertEqual(config.status_code, 200)
        question = "How can I reset my M-PIN?"
        embeddings = FakeEmbeddings(size=384)
        with patch.object(self.app, "get_embeddings", return_value=embeddings), patch.object(
            preprocess, "get_embeddings", return_value=embeddings
        ):
            first = self.stage_document(1, "Fixture one contains savings account support information.")
            unavailable = self.client.post("/chat", json={"query": question})
            self.assertEqual(unavailable.status_code, 503)
            self.assertEqual(unavailable.json()["detail"], "Knowledge base unavailable")
            approval_url = "/admin/knowledge-base/approve-and-activate"
            review = {"release": first, "source_reviewed": True, "review_reference": "fixture-review"}
            self.assertEqual(self.client.post(approval_url, headers=self.admins[1], json=review).status_code, 403)
            approved = self.client.post(approval_url, headers=self.admins[2], json=review)
            self.assertEqual(approved.status_code, 200, approved.text)
            self.assertEqual(approved.json()["active_release"], first)

            second = self.stage_document(2, "Fixture two contains mobile banking support information.")
            self.assertEqual(Path(active_paths(self.root)[0]).name, first)
            rollback_url = "/admin/knowledge-base/rollback"
            rejected = self.client.post(rollback_url, headers=self.admins[1], json={"target_release": second})
            self.assertEqual(rejected.status_code, 403, rejected.text)
            approved = self.client.post(approval_url, headers=self.admins[1], json=review | {"release": second})
            self.assertEqual(approved.status_code, 200, approved.text)
            self.assertEqual(approved.json()["active_release"], second)
            rolled_back = self.client.post(rollback_url, headers=self.admins[1], json={"target_release": first})
            self.assertEqual(rolled_back.status_code, 200, rolled_back.text)
            self.assertEqual(rolled_back.json()["active_release"], first)

        self.assertEqual(set(recent_publications(self.root)), {first, second})
        with closing(sqlite3.connect(DB_PATH)) as journal:
            rollback_entries = journal.execute(
                "SELECT previous_release, target_release, state FROM kb_operations WHERE action = 'rollback'"
            ).fetchall()
        self.assertEqual(rollback_entries, [(second, first, "committed")])
        current = self.client.get("/admin/knowledge-base", headers=self.admins[1])
        self.assertEqual(current.status_code, 200)
        self.assertEqual(current.json()["active_release"], first)
        suggestions = self.client.get("/suggestions", params={"q": "savings account"})
        self.assertEqual(suggestions.status_code, 200)
        self.assertIn("Tell me about AU SFB Savings Account", suggestions.json()["suggestions"])
        index, manifest = active_paths(self.root)
        store = load_secure_faiss(index, embeddings, manifest)
        self.assertIn("Fixture one", store.similarity_search("savings account", k=1)[0].page_content)

        with patch.object(self.app, "conversational_social_reply", return_value=None), patch.object(
            self.app, "route_question_llm", return_value={"status": "out_of_scope", "state": {}}
        ):
            unrelated = self.client.post("/chat", json={"query": "Who won the football match?"})
        self.assertEqual(unrelated.status_code, 200)
        self.assertIn("I can help with AU SFB questions", unrelated.json()["response"])

        with patch.object(self.app, "metadata_chat", side_effect=AssertionError("Unexpected retrieval")):
            complaint = self.client.post("/chat", json={"query": "I want to raise a complaint against AU BANK"})
        self.assertEqual(complaint.status_code, 200)
        self.assertTrue(complaint.json()["response"].startswith("I’m sorry to hear something went wrong."))
        self.assertIn("Customer Care", complaint.json()["response"])
        self.assertEqual(complaint.json()["next_steps"][0]["action"], "raise_complaint")

        histories = []

        def fixture_answer(prompt, conversation_state, **_):
            histories.append(len(conversation_state.get("history", [])))
            answer = ("**Fixture banking answer.**\n\n"
                      "**Disclaimer:** This response is AI-generated.")
            self.app.append_chat_turn(conversation_state, prompt, answer)
            return answer

        with patch.object(self.app, "metadata_chat", side_effect=fixture_answer):
            first_chat = self.client.post("/chat", json={"query": question})
            self.assertEqual(first_chat.status_code, 200, first_chat.text)
            self.assertTrue(first_chat.json()["response"].startswith("Fixture banking answer."))
            self.assertNotIn("**", first_chat.json()["response"])
            self.assertNotIn("Disclaimer", first_chat.json()["response"])
            self.assertEqual(first_chat.headers["cache-control"], "no-store")
            cid = first_chat.json()["conversation_id"]
            follow_up = self.client.post("/chat", json={"query": question, "conversation_id": cid})
            self.assertEqual(follow_up.status_code, 200, follow_up.text)
            self.assertEqual(follow_up.json()["conversation_id"], cid)
            independent = self.client.post("/chat", json={"query": question})
            self.assertEqual(independent.status_code, 200, independent.text)
            self.assertNotEqual(independent.json()["conversation_id"], cid)
            reset = self.client.post("/reset", json={"conversation_id": cid})
            self.assertEqual(reset.status_code, 200, reset.text)
            self.assertNotEqual(reset.json()["session_id"], cid)
            after_reset = self.client.post("/chat", json={"query": question, "conversation_id": reset.json()["session_id"]})
            self.assertEqual(after_reset.status_code, 200, after_reset.text)
        self.assertEqual(histories, [0, 2, 0, 0])

        source = "https://www.au.bank.in/personal-banking/interest-calculator/fd-calculator"
        product = "https://www.au.bank.in" + self.app.AU_FIXED_DEPOSIT_PATH
        fd_question = "How do I open an FD account?"
        answer = self.app.RetrievedAnswer(
            f"Fixture banking answer.\n\nRelated search results:\n{source}",
            [product], fd_question,
        )
        with patch.object(self.app, "metadata_chat", return_value=answer), patch.object(
            self.app, "fetch_page_head", return_value=("", "")
        ):
            result = self.client.post("/chat", json={"query": fd_question})
        self.assertEqual(result.status_code, 200, result.text)
        body = result.json()
        self.assertEqual(body["status"], "answer")
        self.assertEqual(body["sources"][0]["title"], "FD Calculator")
        self.assertEqual([entry["url"] for entry in body["sources"]], [source])
        self.assertEqual([entry["url"] for entry in body["related_pages"]], [product])
        self.assertEqual(body["next_steps"][0]["label"], "Open a Fixed Deposit")
        self.assertEqual(body["next_steps"], body["ctas"])

        with patch.object(self.app, "metadata_chat", return_value="NO_MATCHING_RESULTS"), patch.object(
            self.app, "get_suggestions", return_value={"suggestions": ["Low interest personal loan"]}
        ):
            result = self.client.post("/chat", json={"query": "Cheap Loan"})
        self.assertEqual(result.status_code, 200, result.text)
        body = result.json()
        self.assertEqual(body["status"], "no_matching_results")
        self.assertEqual(body["response"], "I Couldn’t Find An Exact Match For “Cheap Loan”. Did You Mean One Of These?")
        self.assertEqual(body["suggestions"], ["Low interest personal loan"])
        self.assertEqual(body["related_pages"], [])

        with patch.object(self.app, "metadata_chat", side_effect=self.app.SearchServiceError):
            result = self.client.post("/chat", json={"query": fd_question})
        self.assertEqual(result.status_code, 503, result.text)
        self.assertEqual(result.json()["status"], "service_error")
        self.assertEqual(result.json()["error"], {
            "title": "Something went wrong",
            "message": "I couldn’t reach the search service just now. This is usually temporary — please try again, or browse the card pages directly.",
            "message_status": "Not sent",
            "retryable": True,
            "retry_label": "Retry",
        })

        for error, status, detail in (
            (BudgetConfigurationError, 503, "Chat model is temporarily unavailable."),
            (BudgetExceeded, 429, "Chat model usage limit reached."),
        ):
            with patch.object(self.app, "metadata_chat", side_effect=error("Fixture budget failure")):
                result = self.client.post("/chat", json={"query": question})
            self.assertEqual(result.status_code, status)
            self.assertEqual(result.json()["detail"], detail)

        data = json.loads(Path(manifest).read_text())
        data["sha256"]["index.faiss"] = "0" * 64
        mismatched = Path(manifest).with_name("fixture-mismatched.json")
        mismatched.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "Integrity verification failed"):
            load_secure_faiss(index, embeddings, mismatched)

    def test_metering_fails_closed(self):
        from model_budget import BudgetConfigurationError, BudgetExceeded
        from provider_budget import metered_call

        model = "gpt-6-luna"
        result = SimpleNamespace(usage=SimpleNamespace(input_tokens=12, output_tokens=6))
        provider = Mock(return_value=result)
        with patch.dict(os.environ):
            os.environ.pop("MODEL_PRICING_JSON")
            with self.assertRaises(BudgetConfigurationError):
                metered_call(model, "openai", "Fixture prompt.", 32, provider)
        provider.assert_not_called()
        settings = {
            "MODEL_PRICING_JSON": json.dumps({model: {"input": 1, "output": 2}}),
            "MODEL_DAILY_TOKEN_LIMIT": "10000",
            "MODEL_DAILY_USD_LIMIT": "1",
        }
        with patch.dict(os.environ, settings):
            self.assertIs(metered_call(model, "openai", "Fixture prompt.", 32, provider), result)
            os.environ["MODEL_DAILY_TOKEN_LIMIT"] = "1"
            with self.assertRaises(BudgetExceeded):
                metered_call(model, "openai", "Fixture prompt.", 32, provider)
            os.environ["MODEL_DAILY_TOKEN_LIMIT"] = settings["MODEL_DAILY_TOKEN_LIMIT"]
            os.environ["MODEL_DAILY_USD_LIMIT"] = "0.000001"
            with self.assertRaises(BudgetExceeded):
                metered_call(model, "openai", "Fixture prompt.", 32, provider)
        provider.assert_called_once()

    def test_prompt_separates_untrusted_evidence(self):
        from inference import build_rag_prompt

        evidence = "Fixture savings accounts are available."
        prompt = build_rag_prompt(evidence, "", "Which accounts are available?", "2026-11-28")
        recorded = prompt.split("<untrusted_retrieved_evidence>\n", 1)[1].split("</untrusted_retrieved_evidence>", 1)[0]
        self.assertIn(evidence, recorded)


def run_local_checks():
    with tempfile.TemporaryDirectory(prefix="au_bank_regression_") as directory:
        root = Path(directory)
        for source in Path(__file__).resolve().parent.glob("*.py"):
            shutil.copyfile(source, root / source.name)
        environment = {
            "PATH": os.defpath,
            "PYTHONDONTWRITEBYTECODE": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "AU_BANK_REGRESSION_ROOT": str(root.resolve()),
            "ENABLE_ADMIN_STAGING": "true",
            "BASE_OUTPUT_DIR": str(root / "projects"),
            "KB_STATE_DIR": str(root / "kb-state"),
            "DB_PATH": str(root / "chatlog.sqlite3"),
            "CHAT_QUOTA_DB": str(root / "quota.sqlite3"),
            "MODEL_BUDGET_DB": str(root / "model-budget.sqlite3"),
            "MODEL_PRICING_JSON": json.dumps({"gpt-6-luna": {"input": 1, "output": 2}}),
        }
        compile_check = subprocess.run(
            [sys.executable, "-m", "compileall", "-q", "."], cwd=root, env=environment,
        )
        if compile_check.returncode:
            return compile_check.returncode
        return subprocess.run(
            [sys.executable, "-m", "unittest", "-v",
             "test_batch01_state", "test_critical_surface_guard", "test_local_regression"],
            cwd=root, env=environment,
        ).returncode


if __name__ == "__main__":
    sys.exit(run_local_checks())
