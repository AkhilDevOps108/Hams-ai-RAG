param(
    [Parameter(Mandatory = $true)]
    [string]$Question,
    [string]$Collection = "hamsai"
)

$ErrorActionPreference = "Stop"

$body = @{
    collection = $Collection
    question = $Question
    top_k = 8
    rerank_top_k = 4
} | ConvertTo-Json

curl.exe -X POST "http://localhost:8080/v1/rag/query" `
    -H "Content-Type: application/json" `
    -d $body
