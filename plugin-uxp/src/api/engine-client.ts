import {
  autoPathResultSchema,
  type AutoPathResult,
  type JobRequest,
  type JobStatus,
  type VectorizeRequest
} from "../contracts";

export interface EngineHealth {
  status: "ok";
  version: string;
  model: string;
  tokenRequired: boolean;
}

function ensureLoopback(baseUrl: string): string {
  const url = new URL(baseUrl);
  if (url.protocol !== "http:" || url.hostname !== "127.0.0.1") {
    throw new Error("The AI Engine URL must be loopback HTTP at 127.0.0.1.");
  }
  return url.toString().replace(/\/$/, "");
}

export class EngineClient {
  private readonly baseUrl: string;

  constructor(baseUrl = "http://127.0.0.1:8765", private readonly token = "") {
    this.baseUrl = ensureLoopback(baseUrl);
  }

  async health(): Promise<EngineHealth> {
    return this.request<EngineHealth>("/v1/health", { authenticated: false });
  }

  async submitJob(payload: JobRequest): Promise<JobStatus> {
    return this.request<JobStatus>("/v1/jobs", { method: "POST", body: payload });
  }

  async getJob(jobId: string): Promise<JobStatus> {
    return this.request<JobStatus>(`/v1/jobs/${encodeURIComponent(jobId)}`);
  }

  async refine(jobId: string, points: JobRequest["points"], box?: JobRequest["box"]): Promise<JobStatus> {
    return this.request<JobStatus>(`/v1/jobs/${encodeURIComponent(jobId)}/refine`, {
      method: "POST",
      body: { points, box }
    });
  }

  async vectorize(jobId: string, options: VectorizeRequest): Promise<JobStatus> {
    return this.request<JobStatus>(`/v1/jobs/${encodeURIComponent(jobId)}/vectorize`, {
      method: "POST",
      body: options
    });
  }

  async getResult(jobId: string): Promise<AutoPathResult> {
    const value = await this.request<unknown>(`/v1/jobs/${encodeURIComponent(jobId)}/result`);
    return autoPathResultSchema.parse(value);
  }

  async deleteJob(jobId: string): Promise<void> {
    await this.request<void>(`/v1/jobs/${encodeURIComponent(jobId)}`, { method: "DELETE" });
  }

  private async request<T>(
    path: string,
    options: { method?: string; body?: unknown; authenticated?: boolean } = {}
  ): Promise<T> {
    const authenticated = options.authenticated ?? true;
    if (authenticated && !this.token.trim()) {
      throw new Error("Enter the local AI Engine token before submitting image pixels.");
    }
    const response = await fetch(`${this.baseUrl}${path}`, {
      method: options.method ?? "GET",
      headers: {
        ...(options.body ? { "Content-Type": "application/json" } : {}),
        ...(authenticated ? { "X-Auto-Path-Token": this.token } : {})
      },
      body: options.body ? JSON.stringify(options.body) : undefined
    });
    if (!response.ok) {
      const detail = await response.text();
      throw new Error(`AI Engine ${response.status}: ${detail || response.statusText}`);
    }
    if (response.status === 204) return undefined as T;
    return await response.json() as T;
  }
}
