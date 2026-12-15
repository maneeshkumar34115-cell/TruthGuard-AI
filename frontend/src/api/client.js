const API_BASE =
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000/api/v1";

export class ApiError extends Error {
  constructor(message, { status, code, details } = {}) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code || "API_ERROR";
    this.details = details || null;
  }
}

async function request(path, options = {}) {
  let response;
  try {
    response = await fetch(`${API_BASE}${path}`, options);
  } catch {
    throw new ApiError(
      "Cannot reach TruthGuard AI backend server. Make sure FastAPI is running.",
      { status: 0, code: "NETWORK_ERROR" }
    );
  }

  let data = null;
  try {
    data = await response.json();
  } catch {
    data = null;
  }

  if (!response.ok) {
    const errObj = data?.error || {};
    throw new ApiError(
      errObj.message || `Request failed with status ${response.status}`,
      {
        status: response.status,
        code: errObj.code || "HTTP_ERROR",
        details: errObj.details || null
      }
    );
  }

  return data;
}

export function fetchHealth() {
  return request("/health");
}

export function detectText({ headline, article, modelType }) {
  return request("/detect/text", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      headline,
      article,
      model_type: modelType
    })
  });
}

export function detectImage(pipeline, file) {
  const formData = new FormData();
  formData.append("file", file);
  const endpoint =
    pipeline === "manipulated"
      ? "/detect/image/manipulated"
      : "/detect/image/ai-generated";

  return request(endpoint, {
    method: "POST",
    body: formData
  });
}

export function fetchHistory({ modality = "", limit = 25, offset = 0 } = {}) {
  const params = new URLSearchParams({
    limit: String(limit),
    offset: String(offset)
  });
  if (modality) params.set("modality", modality);
  return request(`/history?${params.toString()}`);
}

export function deleteHistoryItem(id) {
  return request(`/history/${id}`, { method: "DELETE" });
}
