Option Explicit

Dim fso, shell, scriptDir, streamlitExe, url, i
Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")

scriptDir = fso.GetParentFolderName(WScript.ScriptFullName)
streamlitExe = fso.BuildPath(scriptDir, ".venv\Scripts\streamlit.exe")
url = "http://localhost:8501"

If Not fso.FileExists(streamlitExe) Then
    MsgBox "Virtual environment not found (.venv\Scripts\streamlit.exe)." & vbCrLf & _
           "Please run: python -m venv .venv && .venv\Scripts\python.exe -m pip install -r requirements.txt", _
           vbCritical, "Video_Craftsman"
    WScript.Quit 1
End If

Function IsServerReady(checkUrl)
    On Error Resume Next
    Dim http
    Set http = CreateObject("MSXML2.ServerXMLHTTP.6.0")
    http.setTimeouts 400, 400, 400, 400
    http.Open "GET", checkUrl, False
    http.Send
    IsServerReady = (Err.Number = 0 And http.Status = 200)
    On Error GoTo 0
End Function

' If Streamlit is already running on 8501, just open the browser
If IsServerReady(url & "/_stcore/health") Then
    shell.Run url, 1, False
    WScript.Quit 0
End If

shell.CurrentDirectory = scriptDir
shell.Environment("Process")("VC_AUTO_EXIT") = "1"
shell.Run """" & streamlitExe & """ run app.py --server.port 8501 --server.headless true", 0, False

' Wait up to 15 seconds for server health before opening browser
For i = 1 To 30
    WScript.Sleep 500
    If IsServerReady(url & "/_stcore/health") Then
        Exit For
    End If
Next

shell.Run url, 1, False
