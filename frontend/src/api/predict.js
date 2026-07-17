const API_BASE_URL = "http://127.0.0.1:8000";

function formatApiError(data) {
  if (!data?.detail) {
    return "Prediction request failed";
  }

  if (typeof data.detail === "string") {
    return data.detail;
  }

  if (Array.isArray(data.detail)) {
    return data.detail
      .map((item) => {
        const location = Array.isArray(item.loc) ? item.loc.slice(1).join(".") : "request";
        return `${location}: ${item.msg}`;
      })
      .join(" ");
  }

  return "Prediction request failed";
}

export async function submitPrediction(formValues) {
  const response = await fetch(`${API_BASE_URL}/predict`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json"
    },
    body: JSON.stringify({
      request_id: `frontend-${Date.now()}`,
      model_version: "final_tuned_catboost_run22",
      inputs: formValues
    })
  });

  const data = await response.json();

  if (!response.ok) {
    throw new Error(formatApiError(data));
  }

  return data;
}

export async function checkBackendHealth() {
  const response = await fetch(`${API_BASE_URL}/health`);
  const data = await response.json();

  if (!response.ok) {
    throw new Error("Backend health check failed");
  }

  return data;
}
