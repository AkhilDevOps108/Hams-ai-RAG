param(
    [string]$Collection = "hamsai",
    [string]$PdfPath = "C:\Users\NACHIKETH\Downloads\HamsAI_RAG_Assessment.pdf"
)

$ErrorActionPreference = "Stop"

$body = @{
    path = $PdfPath
    collection = $Collection
} | ConvertTo-Json

curl.exe -X POST "http://localhost:8080/v1/ingest/pdf" `
    -H "Content-Type: application/json" `
    -d $body
