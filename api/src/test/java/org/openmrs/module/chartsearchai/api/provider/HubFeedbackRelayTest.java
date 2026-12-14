/**
 * This Source Code Form is subject to the terms of the Mozilla Public License,
 * v. 2.0. If a copy of the MPL was not distributed with this file, You can
 * obtain one at http://mozilla.org/MPL/2.0/. OpenMRS is also distributed under
 * the terms of the Healthcare Disclaimer located at http://openmrs.org/license.
 *
 * Copyright (C) OpenMRS Inc. OpenMRS is a registered trademark and the OpenMRS
 * graphic logo is a trademark of OpenMRS Inc.
 */
package org.openmrs.module.chartsearchai.api.provider;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.Map;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.sun.net.httpserver.HttpServer;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.openmrs.Patient;
import org.openmrs.User;
import org.openmrs.module.chartsearchai.model.ChartSearchAuditLog;

public class HubFeedbackRelayTest {

	private static final ObjectMapper MAPPER = new ObjectMapper();

	private HttpServer server;

	@AfterEach
	public void tearDown() {
		if (server != null) {
			server.stop(0);
		}
	}

	@Test
	public void derivesFeedbackEndpointStrictlyFromChatCompletionsUrl() {
		assertEquals("http://med-agent-hub:8080/v1/medlog/feedback",
				HubFeedbackRelay.deriveFeedbackEndpoint("http://med-agent-hub:8080/v1/chat/completions"));
		assertNull(HubFeedbackRelay.deriveFeedbackEndpoint(""));
		assertNull(HubFeedbackRelay.deriveFeedbackEndpoint(null));
		assertNull(HubFeedbackRelay.deriveFeedbackEndpoint("http://med-agent-hub:8080/custom"));
	}

	@Test
	@SuppressWarnings("unchecked")
	public void relaysClinicianThumbsAndCommentWithBearerAuthAndTraceparent() throws Exception {
		AtomicReference<String> authHeader = new AtomicReference<>();
		AtomicReference<String> tpHeader = new AtomicReference<>();
		AtomicReference<Map<String, Object>> receivedJson = new AtomicReference<>();

		server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
		server.createContext("/v1/medlog/feedback", exchange -> {
			byte[] raw = exchange.getRequestBody().readAllBytes();
			authHeader.set(exchange.getRequestHeaders().getFirst("Authorization"));
			tpHeader.set(exchange.getRequestHeaders().getFirst("traceparent"));
			receivedJson.set(MAPPER.readValue(raw, Map.class));
			byte[] reply = "{\"status\":\"accepted\"}".getBytes(StandardCharsets.UTF_8);
			exchange.getResponseHeaders().set("Content-Type", "application/json");
			exchange.sendResponseHeaders(202, reply.length);
			try (OutputStream out = exchange.getResponseBody()) {
				out.write(reply);
			}
		});
		server.start();

		String endpoint = "http://127.0.0.1:" + server.getAddress().getPort() + "/v1/chat/completions";
		HubFeedbackRelay relay = new HubFeedbackRelay() {
			@Override
			protected String configuredHubEndpoint() {
				return endpoint;
			}

			@Override
			protected String apiKey() {
				return "hub-secret-key";
			}
		};

		Patient patient = new Patient(7);
		patient.setUuid("pat-uuid-7");
		User user = new User(3);
		user.setUuid("usr-uuid-3");

		ChartSearchAuditLog audit = new ChartSearchAuditLog();
		audit.setAuditLogId(42);
		audit.setPatient(patient);
		audit.setUser(user);
		audit.setConversationUuid("conv-uuid-1");
		audit.setMedlogRunId("11111111-1111-4111-8111-111111111111");
		audit.setMedlogOutputEventId("22222222-2222-4222-8222-222222222222");
		audit.setRating("positive");
		audit.setFeedbackComment("Cited viral load observation accurately.");

		assertTrue(relay.relayAsync(audit).get(5, TimeUnit.SECONDS));
		assertEquals("Bearer hub-secret-key", authHeader.get());
		assertTrue(tpHeader.get() != null && tpHeader.get().startsWith("00-"));
		assertEquals("11111111-1111-4111-8111-111111111111", receivedJson.get().get("medlog_run_id"));
		assertEquals("22222222-2222-4222-8222-222222222222", receivedJson.get().get("output_event_id"));
		assertEquals("positive", receivedJson.get().get("rating"));
		assertEquals("Cited viral load observation accurately.", receivedJson.get().get("comment"));
		assertEquals("openmrs-chartsearchai", receivedJson.get().get("caller_id"));
		assertEquals("usr-uuid-3", receivedJson.get().get("user_id"));
		assertEquals("conv-uuid-1", receivedJson.get().get("session"));
		assertEquals("pat-uuid-7", receivedJson.get().get("patient"));
		assertEquals("42", receivedJson.get().get("audit_log_id"));
	}

	@Test
	public void skipsBundledRowsAndHandlesHubErrorsGracefully() throws Exception {
		server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
		server.createContext("/v1/medlog/feedback", exchange -> {
			exchange.getRequestBody().readAllBytes();
			exchange.sendResponseHeaders(503, -1);
			exchange.close();
		});
		server.start();

		String endpoint = "http://127.0.0.1:" + server.getAddress().getPort() + "/v1/chat/completions";
		HubFeedbackRelay relay = new HubFeedbackRelay() {
			@Override
			protected String configuredHubEndpoint() {
				return endpoint;
			}

			@Override
			protected String apiKey() {
				return null;
			}
		};

		// Bundled provider row without MedLog IDs is an immediate no-op
		ChartSearchAuditLog bundled = new ChartSearchAuditLog();
		bundled.setRating("positive");
		assertFalse(relay.relayAsync(bundled).get(2, TimeUnit.SECONDS));

		// Hub HTTP 503 returns false cleanly without throwing
		ChartSearchAuditLog hubRow = new ChartSearchAuditLog();
		hubRow.setAuditLogId(99);
		hubRow.setMedlogRunId("11111111-1111-4111-8111-111111111111");
		hubRow.setMedlogOutputEventId("22222222-2222-4222-8222-222222222222");
		hubRow.setRating("negative");
		assertFalse(relay.relayAsync(hubRow).get(5, TimeUnit.SECONDS));
	}
}
