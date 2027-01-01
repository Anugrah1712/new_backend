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

    def test_sensitive_turn_stops_before_session_or_model(self):
        from fastapi.testclient import TestClient
        inputs = [
            "my customer ID is AB-23X and my name is Test Person",
            "registered phone +91 99999 00000",
            "My account number 1234-5678-9012",
            "test@example.invalid", "OTP: 738 219", "CVV is 123",
            "PAN ABCDE1234F", "my UPI id is test@bank", "my name is Test Person",
            "१२३४ ५६७८ ९०१२", "my DOB is 2/3/91", "Cheap Loan. My password is fixture-secret.",
        ]
        with (
            TestClient(self.app.app, client=("127.0.0.71", 50100)) as client,
            patch.object(self.app.chat_sessions, "turn", side_effect=AssertionError("session touched")) as session,
            patch("inference.run_chat_model", side_effect=AssertionError("model called")) as model,
            patch.object(self.app, "_process_chat", side_effect=AssertionError("entered pipeline")) as pipeline,
        ):
            for query in inputs:
                result = client.post("/chat", json={"query": query})
                self.assertEqual(result.json().get("status"), "privacy_blocked", query)
                self.assertNotIn(query, result.text)
                row = self.app.conn.execute("SELECT question,answer,ip FROM chatlog ORDER BY id DESC LIMIT 1").fetchone()
                self.assertRegex(row[0], r"^\[REDACTED:[A-Z_]+\]$")
                self.assertEqual(row[1],result.json()["response"])
                self.assertIsNone(row[2])
            session.assert_not_called()
            model.assert_not_called()
            pipeline.assert_not_called()
            self.assertEqual(client.post("/suggestions", json={"q": inputs[0]}).json(), {"suggestions": []})

    def test_privacy_variants(self):
        from chat_privacy import sensitive_kind
        invalid = self.client.post("/suggestions", json={"q": ["private@example.invalid"]})
        self.assertEqual(invalid.status_code, 422)
        self.assertNotIn("private@example.invalid", invalid.text)
        for text in ("AB123XY", "AU123XYZ", "CIF: AB-19X", "ID: XYZ123", "customer_id=ab12cd",
                     "a/c no. 12-34-56", "99\u200b999 00000", "registered mobile ९९९९९०००००",
                     "DOB 30 December 1991", "मेरा नाम परीक्षण है", "123 is my CVV",
                     "card details 1111 2222 3333 4444", "email test%40example.invalid",
                     "account holder: Example Person", "customer id is BLUE", "UPI PIN: 4321",
                     "my customer number: QW-XY", "my phone is nine eight seven six five four"):
            self.assertIsNotNone(sensitive_kind(text), text)


    def test_log_defence_and_product_questions(self):
        from chat_privacy import sensitive_kind
        for question in ("How do I reset my password online?", "How can I reset my M-PIN?", "Where do I find my customer ID?",
                         "How do I change my registered phone number?", "Open AU 0101",
                         "What is the interest on ₹1,00,000 for 2 years?"):
            self.assertIsNone(sensitive_kind(question), question)
        self.app.save_chat_log("My phone 9999900000", "user@example.invalid", "au-bank")
        row = self.app.conn.execute("SELECT question,answer,ip FROM chatlog ORDER BY id DESC LIMIT 1").fetchone()
        self.assertTrue(all(value.startswith("[REDACTED:") for value in row[:2]))
        self.assertIsNone(row[2])

    def test_empty_unauthenticated_reset_rejected_before_session_access(self):
        with patch.object(self.app.chat_sessions, "reset") as reset:
            response = self.client.post(
                "/reset", content=b"",
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            )
        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.headers["www-authenticate"], "Bearer")
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertNotIn("session_id", response.json())
        reset.assert_not_called()

    def test_reset_expiry_and_inflight_turn(self):
        from safe_session import ChatSessions
        sessions = ChatSessions(ttl_seconds=30)
        with patch("safe_session.time.monotonic", return_value=100):
            with sessions.turn(None) as (cid, state, credential):
                state["product"] = "test"
        with patch("safe_session.time.monotonic", return_value=131):
            self.assertIsNone(sessions.reset(cid, credential.encode()))
        with sessions.turn(None) as (cid, state, credential):
            state["product"] = "test"
        with sessions.turn(cid) as (_, state, followup):
            self.assertIsNone(followup)
            self.assertTrue(sessions.reset(cid, credential.encode()))
        with sessions.turn(cid) as (fresh, state, _):
            self.assertNotEqual(fresh, cid)
            self.assertEqual(state, {})

    def test_route_inventory_and_admin_boundary(self):
        from fastapi.routing import APIRoute
        from fastapi.testclient import TestClient
        from critical_surface_guard import ADMIN_ROUTES, PUBLIC_ROUTES, SESSION_ROUTES

        routes = {
            (method, route.path): route
            for route in self.app.app.routes if isinstance(route, APIRoute)
            for method in route.methods
        }
        self.assertEqual(set(routes), ADMIN_ROUTES | PUBLIC_ROUTES | SESSION_ROUTES)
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
            ("what's up", "Hey!"),
            ("How are you?", "thanks for asking"),
            ("My birthday today", "Happy birthday!"),
            ("who r u", "I’m Auro"),
            ("I have a complaint", "Could you tell me what happened"),
            ("I want to raise a complain against AU Bank", "Could you tell me what happened"),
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

    def test_cheque_book_request_after_personal_loan(self):
        from fastapi.testclient import TestClient

        with TestClient(self.app.app, client=("127.0.0.11", 50000)) as client, patch.object(
            self.app, "active_paths", side_effect=AssertionError("Unexpected retrieval")
        ):
            loan = client.post("/chat", json={"query": "How can I get a personal loan?"})
            self.assertEqual(loan.status_code, 200)
            self.assertEqual(loan.json()["next_steps"][0]["action"], "apply_personal_loan")
            for _ in range(2):
                response = client.post("/chat", json={
                    "query": "How can i get a new cheque book",
                    "conversation_id": loan.json()["conversation_id"],
                })
                self.assertEqual(response.status_code, 200)
                self.assertIn("Service Request → Cheque Services", response.json()["response"])
                self.assertEqual(response.json()["next_steps"][0]["action"], "view_cheque_book_steps")

    def test_direct_customer_journeys(self):
        from fastapi.testclient import TestClient

        cases = (
            ("How do I track my credit card application?", "Application Status", "track_credit_card_application"),
            ("How do I raise a complaint?", "complaint or feedback form", "raise_complaint"),
            ("Do you have job openings?", "AU SFB Careers", "view_careers"),
            ("Do your cards provide EMI options?", "Xpress EMI", "view_xpress_emi"),
            ("Tell me about personal loans", "unsecured", "apply_personal_loan"),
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
        conversation_id = None
        with patch.object(self.app, "load_session", side_effect=AssertionError("Unexpected session load")):
            for question in ("Who are you?", "Name?"):
                response = client.post("/chat", json={"query": question, "conversation_id": conversation_id})
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json()["response"], "I’m Auro, AU SFB’s virtual assistant.")
                self.assertEqual(response.json()["related_pages"], [])
                conversation_id = response.json()["conversation_id"]
            for question, expected in (
                ("Hindi mae baat kar sakte ho", "Haan, aap AU SFB se juda sawaal Hindi mein pooch sakte hain."),
                ("Tum kaun ho", "Main Auro hoon, AU SFB ka virtual assistant."),
            ):
                body = client.post("/chat", json={"query": question, "conversation_id": conversation_id}).json()
                self.assertEqual(body["response"], expected)
                self.assertEqual(body["language"], "hi-Latn")

    def test_au_scope_guardrails(self):
        from fastapi.testclient import TestClient

        with TestClient(self.app.app, client=("127.0.0.5", 50000)) as client:
            with patch.object(self.app, "load_session", side_effect=AssertionError("Unexpected session load")):
                for question in ("Who is the PM of India?", "What is ONDC?"):
                    body = client.post("/chat", json={"query": question}).json()
                    self.assertIn("I can help with AU SFB questions", body["response"])
                    self.assertEqual(body["sources"], [])
                    self.assertEqual(body["ctas"], [])

                body = client.post("/chat", json={"query": "bsdk"}).json()
                self.assertIn("Please keep our conversation respectful", body["response"])
                self.assertEqual(body["sources"], [])

            banking = "How do I open an FD account?"
            unrelated = "How many moons does Mars have?"
            with (
                patch.object(self.app.os.path, "exists", return_value=True),
                patch.object(self.app.os.path, "isfile", return_value=True),
                patch.object(self.app, "load_session", return_value={"selected_chat_model": "openai/chatgpt"}),
                patch.object(self.app, "active_paths", return_value=(str(self.root), None)),
                patch.object(self.app, "metadata_chat", return_value="Mars has two moons.") as retrieve,
                patch.object(self.app, "enforce_answer_language", side_effect=lambda body, *_: body),
                patch.object(self.app, "_published_evidence_index", return_value=(object(), object())),
                patch.object(self.app, "answer_from_published_evidence", return_value=None) as recover,
                patch("inference.run_chat_model", side_effect=["ALLOW with explanation", "ALLOW", "DENY"]),
            ):
                body = client.post("/chat", json={"query": unrelated}).json()
                self.assertIn("I can help with AU SFB questions", body["response"])
                retrieve.assert_not_called()
                body = client.post("/chat", json={"query": banking}).json()
                self.assertEqual(body["status"], "no_matching_results")
                self.assertEqual(body["related_pages"], [])
                retrieve.assert_called_once()
                recover.assert_called_once()

    def test_semantic_abuse_requests_respect_without_retrieval(self):
        from fastapi.testclient import TestClient

        with (
            TestClient(self.app.app, client=("127.0.0.13", 50000)) as client,
            patch.object(self.app.os.path, "exists", return_value=True),
            patch.object(self.app.os.path, "isfile", return_value=False),
            patch.object(self.app, "load_session", return_value={"selected_chat_model": "openai/chatgpt"}),
            patch.object(self.app, "active_paths", return_value=(str(self.root), None)),
            patch.object(self.app, "metadata_chat", side_effect=AssertionError("Unexpected retrieval")),
            patch("inference.run_chat_model", return_value="ABUSE") as classify,
        ):
            for query in ("lawde", "jhatu", "behen k lawde", "teri maa ki aankh"):
                with self.subTest(query=query):
                    result = client.post("/chat", json={"query": query})
                    self.assertEqual(result.status_code, 200, result.text)
                    body = result.json()
                    self.assertEqual(body["response"], self.app.respectful_reply(body["language"]))
                    self.assertEqual(body["sources"], [])
            self.assertEqual(classify.call_count, 4)
            self.assertIn("Romanized Hindi", classify.call_args.kwargs["classification_rules"])

    def test_banking_abbreviations_after_scope_redirect(self):
        from fastapi.testclient import TestClient

        rate = self.app.RetrievedAnswer(
            "The highest rate for a regular retail fixed deposit is in our rate table."
            "\n\nRelated search results:\nhttps://www.au.bank.in/interest-rates/fixed-deposit-interest-rates",
            [], "what is the highest rate for a fixed deposit?",
        )
        with (
            TestClient(self.app.app, client=("127.0.0.6", 50000)) as client,
            patch.object(self.app.os.path, "exists", return_value=True),
            patch.object(self.app.os.path, "isfile", return_value=True),
            patch.object(self.app, "load_session", return_value={"selected_chat_model": "openai/chatgpt"}),
            patch.object(self.app, "active_paths", return_value=(str(self.root), None)),
            patch.object(self.app, "metadata_chat", side_effect=[
                self.app.RetrievedAnswer(
                    "AU SFB offers credit cards.\n\nRelated search results:\n"
                    "https://www.au.bank.in/personal-banking/credit-cards", [], "credit card",
                ), rate,
            ]) as retrieve,
            patch.object(self.app, "enforce_answer_language", side_effect=lambda body, *_: body),
            patch.object(self.app, "_related_page_descriptions", side_effect=lambda urls, *_: self.app._source_cards(urls)),
            patch("inference.run_chat_model", side_effect=["DENY", "ALLOW", "ALLOW", "ALLOW", "ALLOW"]) as classify,
        ):
            conversation_id = None
            for question, expected in (
                ("who won IPL'26?", "I can help with AU SFB questions"),
                ("I need a PL", "start a personal loan application"),
                ("I need a PL", "start a personal loan application"),
                ("let me know about cc", "We offer credit cards"),
                ("what is the highest rate for a FD?", "highest rate for a regular retail fixed deposit"),
            ):
                response = client.post("/chat", json={"query": question, "conversation_id": conversation_id})
                self.assertEqual(response.status_code, 200, response.text)
                body = response.json()
                self.assertIn(expected, body["response"])
                conversation_id = body["conversation_id"]
            self.assertEqual(retrieve.call_count, 2)
            self.assertEqual(body["related_pages"], body["sources"])
            self.assertIn("fixed deposit", retrieve.call_args.kwargs["prompt"])
            scope_data = json.loads(classify.call_args_list[3].args[2])
            self.assertIn("fixed deposit", scope_data["banking_abbreviation_interpretation"])

    def test_published_passage_recovers_an_unmapped_service(self):
        from fastapi.testclient import TestClient

        url = "https://www.au.bank.in/support/fixture-service"
        excerpt = "The AU fixture service sends a confirmation to your registered email address."
        document = SimpleNamespace(page_content=excerpt, metadata={"source_url": url})
        store = SimpleNamespace(index=object(), docstore=object(), index_to_docstore_id={})
        question = "Where will AU SFB send my fixture service confirmation?"
        valid = {
            "answer": excerpt + " A courier will also deliver a paper copy.",
            "citations": [{"id": "1", "quote": excerpt}],
        }
        forged = {"answer": excerpt, "citations": [{"id": "1", "quote": "This quote does not appear in the evidence."}]}
        with (
            TestClient(self.app.app, client=("127.0.0.7", 50000)) as client,
            patch.object(self.app.os.path, "exists", return_value=True),
            patch.object(self.app.os.path, "isfile", return_value=True),
            patch.object(self.app, "load_session", return_value={"selected_chat_model": "openai/chatgpt"}),
            patch.object(self.app, "active_paths", return_value=(str(self.root), None)),
            patch.object(self.app, "metadata_chat", return_value="NO_MATCHING_RESULTS"),
            patch.object(self.app, "_published_evidence_index", return_value=(object(), store)),
            patch.object(self.app, "get_suggestions", return_value={"suggestions": []}),
            patch.object(self.app, "enforce_answer_language", side_effect=lambda body, *_: body),
            patch.object(self.app, "_related_page_descriptions", side_effect=lambda urls, *_: self.app._source_cards(urls)),
            patch("inference._hybrid_documents", return_value=[document]),
            patch("inference.run_chat_model", side_effect=[
                "UNCERTAIN", json.dumps(valid), json.dumps({"answer": excerpt, "quote": excerpt}),
                "ALLOW", json.dumps(forged),
            ]) as model,
        ):
            answer = client.post("/chat", json={"query": question})
            self.assertEqual(answer.status_code, 200, answer.text)
            self.assertEqual(answer.json()["response"], excerpt)
            self.assertEqual(answer.json()["sources"][0]["url"], url)
            verification = json.loads(model.call_args_list[2].args[2])
            self.assertIn(excerpt, verification["source_passages"])
            rejected = client.post("/chat", json={"query": question})
            self.assertEqual(rejected.status_code, 200, rejected.text)
            self.assertEqual(rejected.json()["status"], "no_matching_results")
            self.assertEqual(rejected.json()["sources"], [])

    def test_reference_guidance_requires_a_matching_indexed_page(self):
        from inference import published_reference_urls

        url = "https://www.au.bank.in/personal-banking/debit-cards/visa-platinum-debit-card"
        records = [{"url": url, "product": ["platinum_debit_card"]}]
        with patch("inference.indexed_source_urls", return_value={url}):
            self.assertEqual(published_reference_urls("Tell me about AU SFB Visa Card", records, object()), [url])
            self.assertEqual(published_reference_urls("Who won a Visa Card giveaway?", records, object()), [])
        with patch("inference.indexed_source_urls", return_value=set()):
            self.assertEqual(published_reference_urls("Tell me about AU SFB Visa Card", records, object()), [])

    def test_budget_exhaustion_returns_only_matching_published_links(self):
        from fastapi.testclient import TestClient
        from model_budget import BudgetExceeded

        url = "https://www.au.bank.in/personal-banking/term-deposits/fixed-deposits"
        card = "https://www.au.bank.in/personal-banking/credit-cards/fixture-credit-card"
        exc = BudgetExceeded("Daily model token or spending budget exhausted")
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            manifest = directory / "manifest.json"
            manifest.touch()
            metadata = [{
                "url": url, "category": "main", "product": ["fixed_deposit"],
                "summary": "Explore AU SFB fixed deposits.",
            }, {
                "url": card, "category": "main", "product": ["credit_card"],
                "summary": "A premium card with international travel, lounge and luxury benefits.",
            }]
            (directory / "metadata.json").write_text(json.dumps(metadata))
            with (
                TestClient(self.app.app, client=("127.0.0.9", 50000)) as client,
                patch.object(self.app, "active_paths", return_value=(str(directory), str(manifest))),
                patch.object(self.app, "load_session", return_value={"selected_chat_model": "openai/chatgpt"}),
                patch.object(self.app.os.path, "exists", return_value=True),
                patch.object(self.app, "_published_reference_index", return_value={url, card}),
                patch.object(self.app, "_published_travel_cards", return_value=[]),
                patch("related_page_metadata.fetch_page_head", side_effect=AssertionError("Unexpected live fetch")),
                patch("inference.run_chat_model", side_effect=exc) as model,
            ):
                answer = client.post("/chat", json={"query": "What is the highest rate for an FD?"})
                self.assertEqual(answer.status_code, 200, answer.text)
                self.assertEqual(answer.json()["mode"], "source_guidance")
                self.assertEqual(answer.json()["sources"][0]["url"], url)
                model.assert_called_once()
                unrelated = client.post("/chat", json={"query": "Who won the cricket match?"})
                self.assertEqual(unrelated.status_code, 200, unrelated.text)
                self.assertEqual(unrelated.json()["mode"], "support_guidance")
                self.assertEqual(unrelated.json()["sources"], [])
                self.assertTrue(unrelated.json()["help_actions"])
                self.assertEqual(model.call_count, 2)
                for question in ("Best card for international travel", "best luxury card"):
                    guidance = client.post("/chat", json={"query": question})
                    self.assertEqual(guidance.status_code, 200, guidance.text)
                    self.assertEqual(guidance.json()["mode"], "source_guidance")
                    self.assertEqual(guidance.json()["sources"][0]["url"], card)

    def test_catalog_vectors_reuse_shared_pages_and_refresh_changed_text(self):
        from metadata_router import _cached_metadata_vectors
        model = Mock()
        model.embed_documents.side_effect = lambda texts: [[len(t)] for t in texts]
        _cached_metadata_vectors(["a", "bb"], model)
        rows = _cached_metadata_vectors(["bb", "ccc", "a"], model)
        self.assertEqual(rows.tolist(), [[2], [3], [1]])
        model.embed_documents.assert_called_with(["ccc"])
        other = Mock()
        other.embed_documents.return_value = [[9]]
        self.assertEqual(_cached_metadata_vectors(["a"], other).tolist(), [[9]])

    def test_card_catalogue_and_voice(self):
        for question in [
            "mention me all the credit cards which au sfb offers",
            "Could you please share the full list of credit cards offered by AU Small Finance Bank?",
            "Which credit cards does AU offer?", "List all the types of credit card",
            "list me down all credit cards that au offers", "What credit cards do you offer?", "AU credit cards",
        ]:
            self.assertTrue(self.app.is_card_catalogue_request(question))
        for question in [
            "credit card fees", "list credit cards with lounge access", "how to apply for credit cards",
            "which credit cards am I eligible for?", "recommend credit cards for me",
            "what offers are available for credit cards?", "what are the annual fees for all credit cards?",
        ]:
            self.assertFalse(self.app.is_card_catalogue_request(question))
        url = "https://www.au.bank.in/personal-banking/credit-cards/altura-credit-card"
        record = dict(url=url, category="main", product=["altura_credit_card"], page_title="Altura Credit Card")
        self.assertIsNone(self.app.card_catalogue([record], set()))
        self.assertIn("Altura", self.app.card_catalogue([record], {url})[0])
        for prefix in ["According to the provided information, ", "The document mentions that "]:
            self.assertEqual(self.app.representative_voice(prefix + "AU SFB offers cards."), "We offer cards.")
        self.assertEqual(self.app.representative_voice("Please bring your documents."), "Please bring your documents.")

    def test_fetch_page_head(self):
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
            self.assertEqual(fetch_page_head(url), (
                "Interest & Deposit Rates | AU SFB", "Compare rates for savings accounts and deposits.",
            ))
            stream.assert_called_once()
            self.assertFalse(stream.call_args.kwargs["follow_redirects"])

    def test_related_cards_without_metadata_keep_only_link_text_blank(self):
        url = "https://www.au.bank.in/interest-rates"
        self.assertEqual(self.app._related_page_descriptions([url]), [
            {"url": url, "title": "", "description": ""},
        ])

    def test_related_cards_use_exact_json_metadata(self):
        record = {
            "url": "https://www.au.bank.in/interest-rates",
            "category": "main",
            "product": ["fixed_deposit"],
            "summary": "Routing summary.",
            "page_title": "Interest Rates",
            "page_description": "AU SFB  deposit and savings rates. " * 5,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metadata.json"
            path.write_text(json.dumps([record]), encoding="utf-8")
            with patch("related_page_metadata.fetch_page_head", side_effect=AssertionError("Unexpected live fetch")):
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
        card_records = [{"url": "https://www.au.bank.in/personal-banking/credit-cards",
                         "product": ["credit_card"], "summary": "Credit cards"}]
        with patch("inference.run_chat_model", side_effect=AssertionError("Unexpected classification")):
            benefits = route_question_llm("benifits", card_records, {
                "products": ["credit_card"], "last_banking_question": "Tell me about credit cards",
            }, "gpt-6-luna")
            travel = route_question_llm("travel", card_records, benefits["state"], "gpt-6-luna")
        self.assertEqual(travel["status"], "recommend")
        self.assertEqual(travel["products"], ["credit_card"])
        self.assertIn("travel", travel["question"])

    def test_lea_request_starts_a_new_topic(self):
        from fastapi.testclient import TestClient

        with (
            TestClient(self.app.app, client=("127.0.0.8", 50000)) as client,
            patch.object(self.app.os.path, "exists", return_value=True),
            patch.object(self.app, "load_session", return_value={"selected_chat_model": "openai/chatgpt"}),
            patch.object(self.app, "active_paths", return_value=(str(self.root), None)),
            patch.object(self.app, "au_scope_allowed", return_value=True) as scope,
            patch.object(self.app, "answer_from_published_evidence", side_effect=AssertionError("Unexpected generation")),
        ):
            loan = client.post("/chat", json={"query": "I want a PL"}).json()
            lea = client.post("/chat", json={
                "query": "How can I file an LEA request?", "conversation_id": loan["conversation_id"],
            })
            self.assertEqual(lea.status_code, 200, lea.text)
            body = lea.json()
            self.assertIn("Notice_Liabilitiesops@aubank.in", body["response"])
            self.assertEqual(body["sources"][0]["url"], self.app.AU_LEA_PDF_URL)
            scope.assert_not_called()
            self.assertIsNone(self.app._lea_submission_contact(
                "How can I file an LEA request and who won the IPL?"
            ))

    def test_reply_to_card_recommendation_keeps_the_suggested_product(self):
        from fastapi.testclient import TestClient
        from metadata_router import route_question_llm

        card_url = "https://www.au.bank.in/premium-banking/credit-cards/zenith-plus-credit-card"
        blog = "https://www.au.bank.in/blogs/credit-card"
        question = "best luxury card"
        preference = "zero cash withdrawal"
        records = [
            {"url": blog, "category": "blog", "product": ["credit_card"]},
            {"url": card_url, "category": "main", "product": ["zenith_plus_credit_card"]},
            {"url": "https://www.au.bank.in/personal-banking/credit-cards/zenith-credit-card",
             "category": "main", "product": ["zenith_credit_card"]},
            {"url": "https://www.au.bank.in/faq/cash",
             "category": "main", "product": ["cash"]},
            {"url": "https://www.au.bank.in/fixture",
             "category": "main", "product": [f"unrelated_fixture_{n}" for n in range(1200)]},
        ]

        def chat(*, prompt, conversation_state, **kwargs):
            route = route_question_llm(prompt, records, conversation_state, "openai/chatgpt")
            conversation_state.update(route["state"])
            if prompt == question:
                conversation_state.update(products=["zenith_credit_card"], product="zenith_credit_card")
                return (
                    "Zenith+ has zero cash withdrawal fees, and Zenith has curated Visa offers. "
                    "Which matters more to you: zero cash withdrawal fees or curated Visa offers?"
                    "\n\nRelated search results:\n" + blog
                )
            self.assertEqual(route["products"], ["zenith_plus_credit_card"])
            self.assertIn(preference, route["question"])
            self.assertIn("Zenith+ Credit Card", route["search_query"])
            self.assertNotIn("curated Visa offers", route["search_query"])
            return (
                "The Zenith+ Credit Card has zero cash withdrawal fees."
                "\n\nRelated search results:\n" + card_url
            )

        def classify(model, context, payload, history, *, classification_rules, **kwargs):
            routing_input = json.loads(payload)
            self.assertEqual(routing_input["current_question"], preference)
            self.assertEqual(routing_input["recent_conversation"][0]["content"], question)
            self.assertIn("curated Visa offers", routing_input["recent_conversation"][1]["content"])
            self.assertIn("resolve what the current message means", classification_rules)
            self.assertIn("zenith_plus_credit_card", routing_input["available_product_ids"])
            self.assertLess(len(payload.encode()), 8000)
            return json.dumps({
                "scope": "in_scope", "intent": "single", "followup": True,
                "products": ["zenith_plus_credit_card"],
                "search_query": "Zenith+ Credit Card zero cash withdrawal fees",
            })

        with (
            TestClient(self.app.app, client=("127.0.0.12", 50000)) as client,
            patch.object(self.app, "active_paths", return_value=(str(self.root), "manifest")),
            patch.object(self.app.os.path, "exists", return_value=True),
            patch.object(self.app.os.path, "isfile", return_value=True),
            patch.object(self.app, "load_session", return_value={"selected_chat_model": "openai/chatgpt"}),
            patch.object(self.app, "au_scope_allowed", return_value=True) as scope,
            patch.object(self.app, "_related_page_descriptions", return_value=[]),
            patch.object(self.app, "_contextual_ctas", return_value=[]),
            patch.object(self.app, "metadata_chat", side_effect=chat),
            patch("inference.run_chat_model", side_effect=classify),
        ):
            first = client.post("/chat", json={"query": question})
            self.assertEqual(first.status_code, 200, first.text)
            followup = client.post("/chat", json={
                "query": preference, "conversation_id": first.json()["conversation_id"],
            })
            self.assertEqual(followup.status_code, 200, followup.text)
            self.assertIn("zero cash withdrawal fees", followup.json()["response"])
            self.assertEqual([source["url"] for source in followup.json()["sources"]], [card_url])
            self.assertIn("Zenith+ has zero cash withdrawal fees",
                          scope.call_args_list[-2].args[2]["history"][-3]["content"])

    def test_chat_acknowledges_context_without_answering_external_topics(self):
        from fastapi.testclient import TestClient
        from inference import generate_cited_answer

        careers = "https://www.au.bank.in/careers"
        loan = "https://www.au.bank.in/personal-banking/personal-loan"
        careers_excerpt = "Explore career paths and programmes at AU SFB."
        offers = []

        def get_offer(model, question, search, embeddings, store, language_instruction, *, offer_only):
            offers.append((question, search, offer_only))
            return generate_cited_answer(
                model, question, search, [(careers, careers_excerpt)], language_instruction,
                offer_only=offer_only,
            )

        cases = (
            (
                "I lost my job",
                [
                    {"verdict": "DENY", "acknowledgment": "I’m sorry to hear you lost your job.",
                     "offer_search": "AU SFB Careers"},
                    {"answer": "If you’d like, you can explore our AU SFB Careers page.",
                     "citations": [{"id": "1", "quote": careers_excerpt}]},
                    "ALLOW",
                ],
                "I’m sorry to hear you lost your job.", "Careers page", [careers],
            ),
            (
                "I’m happy India won the World Cup! What was the score?",
                [{"verdict": "DENY", "acknowledgment": "I’m happy for you!", "offer_search": ""}],
                "I’m happy for you!", "I can help with AU SFB questions", [],
            ),
            (
                "It's my bday today and I need a PL to throw a party",
                [{"verdict": "ALLOW", "acknowledgment": "Happy birthday!", "offer_search": ""}, "ALLOW"],
                "Happy birthday!", "personal loan", [loan],
            ),
        )
        with (
            TestClient(self.app.app, client=("127.0.0.11", 50000)) as client,
            patch.object(self.app, "active_paths", return_value=(str(self.root), "manifest")),
            patch.object(self.app.os.path, "exists", return_value=True),
            patch.object(self.app.os.path, "isfile", return_value=True),
            patch.object(self.app, "load_session", return_value={"selected_chat_model": "openai/chatgpt"}),
            patch.object(self.app, "_published_evidence_index", return_value=(None, None)),
            patch.object(self.app, "answer_from_published_evidence", side_effect=get_offer),
            patch.object(self.app, "_related_page_descriptions", return_value=[]),
            patch.object(self.app, "metadata_chat", return_value=(
                "You can explore an AU SFB personal loan.\n\nRelated search results:\n" + loan
            )),
            patch.object(self.app, "_contextual_ctas", return_value=[]),
        ):
            for question, replies, opening, expected, urls in cases:
                with self.subTest(question=question), patch(
                    "inference.run_chat_model",
                    side_effect=[reply if isinstance(reply, str) else json.dumps(reply) for reply in replies],
                ):
                    response = client.post("/chat", json={"query": question})
                    self.assertEqual(response.status_code, 200, response.text)
                    body = response.json()
                    self.assertTrue(body["response"].startswith(opening), body)
                    self.assertIn(expected, body["response"])
                    self.assertEqual([source["url"] for source in body["sources"]], urls)
        self.assertEqual(offers, [("I lost my job", "AU SFB Careers", True)])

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
        self.assertEqual(self.client.post("/suggestions", json={"q": "savings account"}).json(), suggestions.json())
        index, manifest = active_paths(self.root)
        store = load_secure_faiss(index, embeddings, manifest)
        self.assertIn("Fixture one", store.similarity_search("savings account", k=1)[0].page_content)
        from faiss_manager import load_verified_docstore
        references = load_verified_docstore(index, manifest)
        self.assertEqual(set(references._dict), set(store.docstore._dict))

        with patch.object(self.app, "au_scope_allowed", return_value=False):
            unrelated = self.client.post("/chat", json={"query": "Who won the football match?"})
        self.assertEqual(unrelated.status_code, 200)
        self.assertIn("I can help with AU SFB questions", unrelated.json()["response"])

        with patch.object(self.app, "metadata_chat", side_effect=AssertionError("Unexpected retrieval")):
            complaint = self.client.post("/chat", json={"query": "I want to raise a complaint against AU BANK"})
        self.assertEqual(complaint.status_code, 200)
        self.assertTrue(complaint.json()["response"].startswith("I’m sorry to hear something went wrong."))
        self.assertIn("Customer Care", complaint.json()["response"])
        self.assertEqual(complaint.json()["next_steps"][0]["action"], "raise_complaint")

        scope = patch.object(self.app, "au_scope_allowed", return_value=True)
        scope.start()
        self.addCleanup(scope.stop)
        recovery = patch.object(self.app, "answer_from_published_evidence", return_value=None)
        recovery.start()
        self.addCleanup(recovery.stop)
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
            self.assertNotIn("reset_token", follow_up.json())
            token = first_chat.json()["reset_token"]
            headers = {"Authorization": "Bearer " + token}
            payload = {"conversation_id": cid}
            for invalid in ({}, {"Authorization": "Bearer " + cid},
                            {"Authorization": "Bearer reset_" + "x"*43},
                            [("Authorization", "Bearer "+token)]*2):
                self.assertEqual(self.client.post("/reset", json=payload, headers=invalid).status_code, 401)
            other = {"conversation_id": independent.json()["conversation_id"]}
            self.assertEqual(self.client.post("/reset", json=other, headers=headers).status_code, 403)
            self.assertEqual(self.client.post("/reset", json={}, headers=headers).status_code, 422)
            reset = self.client.post("/reset", json=payload, headers=headers)
            self.assertEqual(self.client.post("/reset", json=payload, headers=headers).status_code, 401)
            other_headers = {"Authorization": "Bearer " + independent.json()["reset_token"]}
            self.assertEqual(self.client.post("/reset", json=other, headers=other_headers).status_code, 200)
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
        with patch.object(self.app, "metadata_chat", return_value=answer):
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
            result = self.client.post("/chat", json={"query": "Cheap Loan."})
        self.assertEqual(result.status_code, 200, result.text)
        body = result.json()
        self.assertEqual(body["status"], "no_matching_results")
        self.assertEqual(body["response"], "I couldn’t find an exact match for your question. Did You Mean One Of These?")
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
        long_prompt = build_rag_prompt(
            evidence * 1500, "User: Earlier question\nUser: Most recent banking topic",
            "Which accounts are available?", "2026-11-28", "Answer in English.",
        )
        self.assertLessEqual(len(long_prompt.encode("utf-8")), 12000)
        self.assertTrue(long_prompt.endswith("follow the AU SFB policy above."))
        self.assertIn("Most recent banking topic", long_prompt)
        self.assertIn("Answer in English.", long_prompt)

    def test_grounded_recommendation_cites_and_focuses_only_used_passage(self):
        from inference import generate_cited_answer

        sources = (
            ("https://www.au.bank.in/cards/first", "The first fixture card does not offer this benefit."),
            ("https://www.au.bank.in/cards/second", "The second fixture card includes the requested benefit."),
        )
        result = {
            "answer": sources[1][1], "focus": "2",
            "citations": [{"id": "2", "quote": sources[1][1]}],
        }
        with patch("inference.run_chat_model", return_value=json.dumps(result)):
            draft = generate_cited_answer("openai/chatgpt", "Which card?", "card benefit", sources, "")
        self.assertIn(sources[1][0], draft)
        self.assertNotIn(sources[0][0], draft)
        self.assertEqual(draft.focus_url, sources[1][0])

    def test_application_links_are_read_from_official_page_markup(self):
        from related_page_metadata import _ApplicationLinks

        parser = _ApplicationLinks("https://www.au.bank.in/personal-banking/products/example")
        parser.feed(
            '<nav><a href="/apply-now">Apply Now</a></nav>'
            '<main><a href="https://external.example/apply">Apply Now</a>'
            '<a href="https://onboarding.au.bank.in/start?ref=fixture">Apply Now</a></main>'
        )
        self.assertEqual(max(parser.links)[1], "https://onboarding.au.bank.in/start?ref=fixture")
        self.assertFalse(any("external.example" in link for _, link in parser.links))

    def test_fd_schedule_uses_exact_published_rows(self):
        from inference import published_rate_table

        url = "https://www.au.bank.in/interest-rates/fixture"
        document = SimpleNamespace(metadata={"source_url": url}, page_content=(
            "[Table 1] Tenures, Interest Rates (per annum), Annualized Yield; "
            "7 Days, 3.50%, -; 1 Month, 4.00%, -; 1 Year, 6.00%, 6.14%\n"
            "[Table 2] Tenures, Interest Rates (per annum), Annualized Yield; "
            "7 Days, 4.00%, -; 1 Month, 4.50%, -; 1 Year, 6.50%, 6.66%\n"
            "1. Retail Interest Rates\n6.14%\n2. Senior Citizen Interest Rates\n6.66%"
        ))
        store = SimpleNamespace(_dict={"rate-sheet": document})
        table = published_rate_table(store, url, "What are the current FD rates?")
        self.assertIn("| 1 Year | 6.00% | 6.50% |", table)
        self.assertNotIn("6.66%", table)
        self.assertIn(url, table)

    def test_fd_investment_max_rate_routes_and_shows_senior_rate_for_age(self):
        from metadata_router import route_question_llm
        from inference import published_rate_table

        records = [{"url": "https://www.au.bank.in/fixed-deposit", "category": "main",
                    "product": ["fixed_deposit"]}]
        question = "need to invest 1 cr my age is 78 where can i invest to get the maximum rate of interest?"
        routed = route_question_llm(question, records, {}, "openai/chatgpt")
        self.assertEqual(routed["product"], "fixed_deposit")
        followed = route_question_llm("AU SFB investment option", records,
                                      {"pending_question": question}, "openai/chatgpt")
        self.assertEqual(followed["product"], "fixed_deposit")
        self.assertIn(question, followed["question"])

        url = "https://www.au.bank.in/interest-rates/fixture"
        document = SimpleNamespace(metadata={"source_url": url}, page_content=(
            "1. Retail Interest Rates\\nTenures: 1 Year; Interest Rates (per annum): 7.00%;\\n"
            "Tenures: 2 Years; Interest Rates (per annum): 7.50%;\\n"
            "Tenures: 3 Years; Interest Rates (per annum): 7.25%;\\n"
            "2. Senior Citizen Interest Rates\\nTenures: 1 Year; Interest Rates (per annum): 7.50%;\\n"
            "Tenures: 2 Years; Interest Rates (per annum): 8.00%;\\n"
            "Tenures: 3 Years; Interest Rates (per annum): 7.75%;\\n"
        ))
        table = published_rate_table(SimpleNamespace(_dict={"rates": document}), url, question)
        self.assertIn("Eligible resident senior citizens: 8.00%", table)
        self.assertNotIn("Retail:", table)

    def test_savings_estimate_applies_incremental_balance_slabs(self):
        from inference import published_savings_interest_estimate

        url = "https://www.au.bank.in/interest-rates/savings-account-interest-rates"
        schedule = (
            "Applicable Interest Rates on Savings Bank Deposits w.e.f. 1 st Oct'2026\n"
            "Balance Slab: Less than INR 1 Lakh; Rate of Interest applicable (per annum): 2.50%\n"
            "Balance Slab: INR 1 Lakh to less than INR 3 Lakhs; Rate of Interest applicable (per annum): 2.50%\n"
            "Balance Slab: INR 3 Lakhs to less than INR 5 Lakhs; Rate of Interest applicable (per annum): 2.75%\n"
            "Balance Slab: INR 5 Lakhs to less than INR 10 Lakhs; Rate of Interest applicable (per annum): 3.50%\n"
            "Balance Slab: INR 10 Lakhs to less than INR 25 Crores; Rate of Interest applicable (per annum): 6.50%\n"
            "Balance Slab: INR 25 Crores to less than INR 100 Crores; Rate of Interest applicable (per annum): 6.75%\n"
            "Savings Account interest will be calculated daily and paid monthly."
        )
        schedule_lines = schedule.splitlines()
        store = SimpleNamespace(_dict={
            "schedule-a": SimpleNamespace(
                metadata={"source_url": url}, page_content="\n".join(schedule_lines[:4])
            ),
            "schedule-b": SimpleNamespace(
                metadata={"source_urls": [url]}, page_content="\n".join(schedule_lines[4:])
            ),
        })
        answer = published_savings_interest_estimate(
            store, url,
            "If I invest 11lcs in my savings account for 1 month, how much interest will I get?",
        )
        self.assertIn("₹3,041.10", answer)
        self.assertIn("Next ₹1,00,000 | 6.50% | ₹534.25", answer)
        self.assertNotIn("₹6,187.50", answer)
        self.assertIn("1 Oct 2026", answer)

    def test_travel_comparison_excludes_cross_sold_account_terms(self):
        from inference import published_travel_comparison
        from metadata_router import card_discovery_preference

        self.assertTrue(card_discovery_preference("let me know the best credit cards for travel purpose"))
        self.assertFalse(card_discovery_preference("let me know the best credit cards for travel and who won IPL"))

        one = "https://www.au.bank.in/personal-banking/credit-cards/fixture-one-credit-card"
        two = "https://www.au.bank.in/personal-banking/credit-cards/fixture-two-credit-card"
        records = [{"url": url, "category": "main", "summary": ""} for url in (one, two)]
        store = SimpleNamespace(_dict={
            "one": SimpleNamespace(metadata={"source_url": one}, page_content=(
                "Lower forex markup fees at 0.99%\nInternational Lounge Access\n"
                "AU Fixture Savings Account\nZero Cross Currency Mark-up on International Transactions"
            )),
            "two": SimpleNamespace(metadata={"source_url": two}, page_content=(
                "Zero Forex Mark-Up Charges\nOne Complimentary International Lounge Visit"
            )),
        })
        result = published_travel_comparison(store, records)
        self.assertEqual([(url, rate) for url, _, rate in result], [(two, 0.0), (one, 0.99)])

    def test_generic_travel_wording_can_answer_without_a_model(self):
        from fastapi.testclient import TestClient

        urls = [
            "https://www.au.bank.in/personal-banking/credit-cards/fixture-one-credit-card",
            "https://www.au.bank.in/personal-banking/credit-cards/fixture-two-credit-card",
        ]
        with (
            TestClient(self.app.app, client=("127.0.0.10", 50000)) as client,
            patch.object(self.app, "active_paths", return_value=(str(self.root), "manifest")),
            patch.object(self.app.os.path, "exists", return_value=True),
            patch.object(self.app.os.path, "isfile", return_value=True),
            patch.object(self.app, "load_session", return_value={"selected_chat_model": "openai/chatgpt"}),
            patch.object(self.app, "_published_travel_cards", return_value=[
                (urls[0], "Fixture One", 0.0), (urls[1], "Fixture Two", 0.99),
            ]),
            patch.object(self.app, "_related_page_descriptions", return_value=[]),
            patch.object(self.app, "au_scope_allowed", side_effect=AssertionError("Unexpected model call")),
        ):
            # Tied fees exercise the generic comparison without reading on-disk product metadata.
            self.app._published_travel_cards.return_value[1] = (urls[1], "Fixture Two", 0.0)
            response = client.post("/chat", json={"query": "let me know the best credit cards for travel purpose"})
            self.assertEqual(response.status_code, 200, response.text)
            body = response.json()
            self.assertIn("within India or abroad", body["response"])
            self.assertEqual([item["url"] for item in body["sources"]], urls)

    def test_ingestion_preserves_directory_provenance(self):
        from docx import Document
        from preprocess import _build_docx_sections

        article = "https://www.au.bank.in/blogs/fixture"
        directory = "https://www.au.bank.in/branch-locator"
        doc = Document()
        for paragraph in (
            f"1. {article}", "Full Text", "Article body",
            f"Source: {directory} | Source dataset: Branch directory",
            "1. Fixture Branch — Fixture State", "Branch name: Fixture Branch",
        ):
            doc.add_paragraph(paragraph)
        sections = _build_docx_sections(doc)
        self.assertEqual(sections[0], ("Article body", [article]))
        self.assertIn("Branch name: Fixture Branch", sections[1][0])
        self.assertEqual(sections[1][1], [directory])


def run_local_checks():
    with tempfile.TemporaryDirectory(prefix="au_bank_regression_") as directory:
        root = Path(directory)
        for source in Path(__file__).resolve().parent.glob("*.py"):
            shutil.copyfile(source, root / source.name)
        shutil.copyfile(Path(__file__).with_name("lea_source.txt"), root / "lea_source.txt")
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
