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

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Properties;
import java.util.concurrent.CompletableFuture;

import com.fasterxml.jackson.databind.ObjectMapper;

import org.openmrs.api.context.Context;
import org.openmrs.module.chartsearchai.ChartSearchAiConstants;
import org.openmrs.module.chartsearchai.model.ChartSearchAuditLog;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Component;

/**
 * Relays clinician thumbs/comment ratings asynchronously to {@code med-agent-hub}
 * ({@code POST /v1/medlog/feedback}) using the existing {@code chartsearchai.hub.endpointUrl}
 * and {@code chartsearchai.hub.apikey} configuration.
 *
 * <p>All fields are read from {@link ChartSearchAuditLog} on the calling OpenMRS request thread
 * before background dispatch so Hibernate proxies and thread-local {@link Context} state are never
 * touched on an HTTP worker thread. Relay failures log a non-PHI warning and never fail the
 * OpenMRS {@code /feedback} response.</p>
 */
@Component("chartSearchAi.hubFeedbackRelay")
public class HubFeedbackRelay {

	private static final Logger log = LoggerFactory.getLogger(HubFeedbackRelay.class);

	private static final String CHAT_COMPLETIONS_SUFFIX = "/v1/chat/completions";

	private static final String FEEDBACK_SUFFIX = "/v1/medlog/feedback";

	private static final ObjectMapper MAPPER = new ObjectMapper();

	private final HttpClient httpClient = HttpClient.newBuilder()
			.connectTimeout(Duration.ofSeconds(5))
			.version(HttpClient.Version.HTTP_1_1)
			.build();

	/** Global-property read seam, overridable in tests. */
	protected String configuredHubEndpoint() {
		return Context.getAdministrationService()
				.getGlobalProperty(ChartSearchAiConstants.GP_HUB_ENDPOINT_URL, "");
	}

	/** Runtime-property API key seam, overridable in tests. */
	protected String apiKey() {
		Properties properties = Context.getRuntimeProperties();
		return properties == null ? null
				: properties.getProperty(ChartSearchAiConstants.RP_HUB_API_KEY);
	}

	/** Timeout for individual async feedback POST requests. */
	protected Duration requestTimeout() {
		return Duration.ofSeconds(5);
	}

	public static String deriveFeedbackEndpoint(String hubChatCompletionsUrl) {
		if (hubChatCompletionsUrl == null) {
			return null;
		}
		String trimmed = hubChatCompletionsUrl.trim();
		if (trimmed.isEmpty() || !trimmed.endsWith(CHAT_COMPLETIONS_SUFFIX)) {
			return null;
		}
		return trimmed.substring(0, trimmed.length() - CHAT_COMPLETIONS_SUFFIX.length())
				+ FEEDBACK_SUFFIX;
	}

	public CompletableFuture<Boolean> relayAsync(ChartSearchAuditLog auditLog) {
		if (auditLog == null) {
			return CompletableFuture.completedFuture(Boolean.FALSE);
		}
		String runId = trimToNull(auditLog.getMedlogRunId());
		String outputEventId = trimToNull(auditLog.getMedlogOutputEventId());
		String rating = trimToNull(auditLog.getRating());
		if (runId == null || outputEventId == null || rating == null) {
			return CompletableFuture.completedFuture(Boolean.FALSE);
		}
		String feedbackUrl = deriveFeedbackEndpoint(configuredHubEndpoint());
		if (feedbackUrl == null) {
			return CompletableFuture.completedFuture(Boolean.FALSE);
		}

		// Snapshot immutable strings on the request thread before async HTTP dispatch.
		Integer auditId = auditLog.getAuditLogId();
		String comment = trimToNull(auditLog.getFeedbackComment());
		String sessionUuid = trimToNull(auditLog.getConversationUuid());
		String patientUuid = auditLog.getPatient() != null ? trimToNull(auditLog.getPatient().getUuid()) : null;
		String userUuid = auditLog.getUser() != null ? trimToNull(auditLog.getUser().getUuid()) : null;
		String key = trimToNull(apiKey());
		String traceparent = HttpHubStreamTransport.mintTraceparent();

		Map<String, Object> payload = new LinkedHashMap<>();
		payload.put("medlog_run_id", runId);
		payload.put("output_event_id", outputEventId);
		payload.put("rating", rating);
		if (comment != null) {
			payload.put("comment", comment);
		}
		payload.put("caller_id", "openmrs-chartsearchai");
		if (userUuid != null) {
			payload.put("user_id", userUuid);
		}
		if (sessionUuid != null) {
			payload.put("session", sessionUuid);
		}
		if (patientUuid != null) {
			payload.put("patient", patientUuid);
		}
		if (auditId != null) {
			payload.put("audit_log_id", String.valueOf(auditId));
		}
		payload.put("traceparent", traceparent);

		try {
			byte[] jsonBytes = MAPPER.writeValueAsBytes(payload);
			HttpRequest.Builder builder = HttpRequest.newBuilder()
					.uri(URI.create(feedbackUrl))
					.timeout(requestTimeout())
					.version(HttpClient.Version.HTTP_1_1)
					.header("Content-Type", "application/json")
					.header("traceparent", traceparent)
					.POST(HttpRequest.BodyPublishers.ofByteArray(jsonBytes));
			if (key != null) {
				builder.header("Authorization", "Bearer " + key);
			}
			return httpClient.sendAsync(builder.build(), HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8))
					.handle((resp, err) -> {
						if (err != null) {
							Throwable cause = err.getCause() == null ? err : err.getCause();
							log.warn("Hub MedLog feedback relay failed for audit row {} ({})",
									auditId, cause.getClass().getSimpleName());
							return Boolean.FALSE;
						}
						int status = resp.statusCode();
						if (status < 200 || status >= 300) {
							log.warn("Hub rejected MedLog feedback relay for audit row {} with HTTP {}",
									auditId, status);
							return Boolean.FALSE;
						}
						return Boolean.TRUE;
					});
		}
		catch (Exception e) {
			log.warn("Could not prepare Hub MedLog feedback relay for audit row {} ({})",
					auditId, e.getClass().getSimpleName());
			return CompletableFuture.completedFuture(Boolean.FALSE);
		}
	}

	private static String trimToNull(String raw) {
		if (raw == null) {
			return null;
		}
		String trimmed = raw.trim();
		return trimmed.isEmpty() ? null : trimmed;
	}
}
