using System;
using System.IO;
using System.Text;
using System.Collections.Generic;
using System.Diagnostics;
using System.Reflection;
using System.Management;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Markup;
using System.Windows.Threading;
using System.Web.Script.Serialization;
using Microsoft.Win32;

namespace RdlStudio {
    internal sealed class Data : Dictionary<string, object> {
        public string S(string k) { return ContainsKey(k) ? Convert.ToString(this[k]) : ""; }
        public bool B(string k) { return S(k) == "True"; }
        public int N(string k) { int n; return int.TryParse(S(k),out n) ? n : 0; }
    }

    internal class Manager {
        static readonly string Here = AppDomain.CurrentDomain.BaseDirectory;
        static readonly string Root = Path.GetFullPath(Path.Combine(Here, ".."));
        static readonly string Python = Path.Combine(Root, @"runtime\python\python.exe");
        const string Ink = "#1C3656", Muted = "#5A708D", Blue = "#1458C6", Teal = "#007B61", Amber = "#9B5909", Red = "#B12A39";
        const string DefaultHint = "이 창을 닫아도 실행 중인 서비스는 계속 작동합니다.";
        Window win;
        DispatcherTimer timer;
        Data status, checks;
        bool acting, probing, checking, testing, closed;
        int lastWorker, failCount;
        DateTime lastCheck, noteUntil;
        string remoteResult="", verifiedHost="";
        readonly Dictionary<string, Row> rows = new Dictionary<string, Row>();
        readonly Dictionary<string, Button> buttons = new Dictionary<string, Button>();
        readonly Dictionary<string, TextBlock> prefs = new Dictionary<string, TextBlock>();
        static Brush Paint(string text) {
            SolidColorBrush brush = new SolidColorBrush((Color)ColorConverter.ConvertFromString(text));
            brush.Freeze();
            return brush;
        }
        T Get<T>(string name) where T:FrameworkElement { return (T)win.FindName(name); }
        TextBlock Text(string name) { return Get<TextBlock>(name); }
        static TextBlock Label(string content, double size, string color, bool bold=false) {
            return new TextBlock { Text=content,FontSize=size,FontWeight=bold?FontWeights.SemiBold:FontWeights.Normal,
                Foreground=Paint(color),VerticalAlignment=VerticalAlignment.Center, TextTrimming=TextTrimming.CharacterEllipsis};
        }
        static Border Line() {
            return new Border { BorderThickness=new Thickness(0,1,0,0),BorderBrush=Paint("#E4EBF4") };
        }
        class Row {
            public TextBlock Detail, State;
            public Border Badge;
            public void Set(string state,string detail,string c) {
                State.Text=state; State.Foreground=Paint(c);
                Detail.Text=detail; Detail.ToolTip=detail;
                Badge.Background=Paint(c==Teal?"#E3F6EF":c==Blue?"#E8F1FF":c==Amber?"#FFF2DB":c==Red?"#FDE9EB":"#EEF2F7");
            }
        }
        void AddRow(string id,string title,string symbol) {
            DockPanel line=new DockPanel();
            Row row=new Row();
            row.State=Label("확인 중",12.5,Muted,true);
            row.State.HorizontalAlignment=HorizontalAlignment.Center;
            row.Badge=new Border {Child=row.State, Background=Paint("#EEF2F7"), Padding=new Thickness(10,4,10,5),
                MinWidth=62,CornerRadius=new CornerRadius(13), VerticalAlignment=VerticalAlignment.Center};
            DockPanel.SetDock(row.Badge,Dock.Right);
            line.Children.Add(row.Badge);
            UIElement visual;
            if(symbol.Length==1){
                TextBlock glyph=Label(symbol,18,Blue);
                glyph.FontFamily=new FontFamily("Segoe MDL2 Assets");glyph.HorizontalAlignment=HorizontalAlignment.Center;
                visual=glyph;
            }else{
                visual=new System.Windows.Shapes.Path {Data=Geometry.Parse(symbol),Stroke=Paint(Blue),
                    StrokeThickness=1.5,StrokeLineJoin=PenLineJoin.Round,StrokeEndLineCap=PenLineCap.Round,
                    Width=20,Height=20,VerticalAlignment=VerticalAlignment.Center,HorizontalAlignment=HorizontalAlignment.Center};
            }
            Border tile = new Border {CornerRadius=new CornerRadius(9), Width=36,Height=36, Background=Paint("#EFF5FE"),Child=visual,Margin=new Thickness(0,0,13,0)};
            line.Children.Add(tile);
            StackPanel labels=new StackPanel {VerticalAlignment=VerticalAlignment.Center,Margin=new Thickness(0,0,9,1)};
            labels.Children.Add(Label(title,14.5,Ink,true));
            row.Detail=Label("상태 확인 중",12.5,Muted);
            row.Detail.Margin=new Thickness(0,3,0,0);
            labels.Children.Add(row.Detail); line.Children.Add(labels);
            Border b=Line();b.Child=line;
            Get<UniformGrid>("Rows").Children.Add(b);
            rows[id]=row;
        }
        void AddPref(string id,string title,string subtitle) {
            DockPanel line=new DockPanel();
            Button toggle = new Button { Style=(Style)win.Resources["Toggle"], ToolTip=title };
            AutomationProperties.SetName(toggle,title);
            DockPanel.SetDock(toggle,Dock.Right);
            line.Children.Add(toggle);
            buttons[id]=toggle;
            StackPanel labels=new StackPanel {VerticalAlignment=VerticalAlignment.Center,Margin=new Thickness(0,0,4,0)};
            labels.Children.Add(Label(title,14,Ink,true));
            TextBlock t=Label(subtitle,12.5,Muted);t.Margin=new Thickness(0,3,0,0);
            prefs[id]=t;labels.Children.Add(t);line.Children.Add(labels);
            Border b=Line(); b.Child=line; Get<UniformGrid>("Prefs").Children.Add(b);
        }
        static BitmapImage Asset(string key) {
            using(Stream stream=Assembly.GetExecutingAssembly().GetManifestResourceStream(key)) {
                BitmapImage image=new BitmapImage();
                image.BeginInit(); image.CacheOption=BitmapCacheOption.OnLoad; image.StreamSource=stream; image.EndInit();
                return image;
            }
        }
        public Window Create() {
            using(Stream src=Assembly.GetExecutingAssembly().GetManifestResourceStream("Panel.xaml"))
                win=(Window)XamlReader.Load(src);
            win.Icon=Asset("Mark.png"); Get<Image>("Logo").Source=win.Icon;
            win.Height=Math.Min(win.Height, SystemParameters.WorkArea.Height-24);
            win.Width=Math.Min(win.Width, SystemParameters.WorkArea.Width-24);
            foreach(string key in new[]{"Logs","OpenSite","Restart","Power","ShareToggle","Check","Copy","PublicCheck"})
                buttons[key]=Get<Button>(key);
            AddRow("api","웹 서버 · API","\uE774");
            AddRow("db","데이터베이스 · 파일 저장소","M3,5 A7,3 0 1 0 17,5 A7,3 0 1 0 3,5 M3,5 V15 C3,19 17,19 17,15 V5 M3,10 C3,14 17,14 17,10");
            AddRow("router","경로 복구 · 이중 검산","\uE8AB");
            AddRow("recovery","미연결 진단 · 복구 제안","M8,4 A2,2 0 1 0 12,4 A2,2 0 1 0 8,4 M2,15 A2,2 0 1 0 6,15 A2,2 0 1 0 2,15 M14,15 A2,2 0 1 0 18,15 A2,2 0 1 0 14,15 M9,6 L5,13 M11,6 L15,13 M6,15 H14");
            AddRow("qwen","Qwen · 대화 및 진단","\uE8F2");
            AddRow("learn","검증된 개선 사례","\uE823");
            AddPref("startup","로그인 시 자동 실행","Windows 로그인 후 서비스 시작");
            AddPref("gpu","Qwen GPU 사용","GPU가 부족하면 CPU 모드로 전환");
            AddPref("learn","복구 사례 학습","동의한 개선 사례만 반영");
            foreach(var item in buttons){
                string key=item.Key;
                item.Value.Click += (s,e)=>Click(key);
            }
            LockControls();
            timer=new DispatcherTimer {Interval=TimeSpan.FromSeconds(5)};
            timer.Tick+=(s,e)=>{if(win.WindowState!=WindowState.Minimized)Refresh();};
            win.StateChanged+=(s,e)=>{if(win.WindowState!=WindowState.Minimized)Refresh();};
            win.Loaded += (s,e)=>{timer.Start();Refresh();};
            win.Closed += (s,e)=>{closed=true;timer.Stop();};
            return win;
        }
        static Data Decode(string text) { return new JavaScriptSerializer().Deserialize<Data>(text); }
        static Task<string> Run(string name,int seconds) {
            return Task.Run(async delegate {
                ProcessStartInfo psi=new ProcessStartInfo {
                    FileName=Python,Arguments="-s -B -X utf8 -u -m desktop."+name, WorkingDirectory=Root,
                    UseShellExecute=false,CreateNoWindow=true,RedirectStandardOutput=true,RedirectStandardError=true,
                    StandardOutputEncoding=Encoding.UTF8,StandardErrorEncoding=Encoding.UTF8
                };
                psi.EnvironmentVariables.Remove("PYTHONHOME");psi.EnvironmentVariables.Remove("PYTHONPATH");
                psi.EnvironmentVariables["PYTHONUTF8"]="1";
                using(Process p=Process.Start(psi)){
                    Task<string> output=p.StandardOutput.ReadToEndAsync(), error=p.StandardError.ReadToEndAsync();
                    if(!p.WaitForExit(seconds*1000)) {
                        if(!name.StartsWith("control ")) { try { p.Kill(); } catch{} }
                        throw new TimeoutException("응답이 늦어지고 있습니다. 상태와 로그를 확인하세요.");
                    }
                    string text=(await output).Trim(), err=(await error).Trim();
                    if(p.ExitCode!=0) {
                        if(name.StartsWith("control ") && (err.StartsWith("GPU") || err.StartsWith("설정"))) throw new Exception(err);
                        throw new Exception("요청을 처리하지 못했습니다. 로그 폴더에서 원인을 확인하세요.");
                    }
                    return text;
                }
            });
        }
        static string AutoState() {
            string file=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Startup),"RDL Studio.lnk");
            if(!File.Exists(file)) return "off";
            try {
                Type type=Type.GetTypeFromProgID("WScript.Shell");
                dynamic shell=Activator.CreateInstance(type);
                dynamic shortcut=shell.CreateShortcut(file);
                string target=shortcut.TargetPath, args=shortcut.Arguments;
                if(!String.Equals(target,Path.Combine(Root,@"runtime\python\pythonw.exe"),StringComparison.OrdinalIgnoreCase)
                   || args.IndexOf(Path.Combine(Root,"run_all.py"),StringComparison.OrdinalIgnoreCase)<0
                   || !args.EndsWith(" supervise")) return "other";
                byte[] flags=Registry.GetValue(@"HKEY_CURRENT_USER\Software\Microsoft\Windows\CurrentVersion\Explorer\StartupApproved\StartupFolder","RDL Studio.lnk",null) as byte[];
                return flags!=null && flags.Length>0 && (flags[0]==3 || flags[0]==7) ? "blocked":"on";
            } catch { return "unknown"; }
        }
        static void WorkerState(Data state){
            if(!state.B("live")) return;
            try {
                // The model can exit after its last successful health response.
                bool model=false;
                using(var query=new ManagementObjectSearcher("SELECT CommandLine FROM Win32_Process WHERE ParentProcessID="+state.N("worker")+" AND Name='python.exe'"))
                using(var results=query.Get()){
                    foreach(ManagementObject child in results) {
                        using(child) {
                            string command=Convert.ToString(child["CommandLine"]);
                            if(String.IsNullOrEmpty(command))return;
                            model |= command.Contains("qwen_worker.py");
                        }
                    }
                }
                if(!model && state.S("gpu")=="ready") state["gpu"]="lost";
            } catch(ManagementException) { } catch(UnauthorizedAccessException) { } catch(System.Runtime.InteropServices.COMException) { }
        }
        void Note(string output,string color=Muted,int seconds=9) {
            Text("Note").Text=output;Text("Note").ToolTip=output;
            Text("Note").Foreground=Text("NoteIcon").Foreground=Paint(color);
            noteUntil=DateTime.Now.AddSeconds(seconds);
        }
        void LockControls() {
            foreach(var item in buttons) item.Value.IsEnabled=false;
            buttons["Logs"].IsEnabled=true;
            buttons["Check"].IsEnabled=!checking && !acting;
            if(status==null)return;
            bool live=status.B("live"), remote=status.B("tunnel"), managed=status.B("supervisor");
            bool free=!acting && !status.B("stopping") && !status.B("reloading") && !status.B("foreign") && failCount==0;
            buttons["OpenSite"].IsEnabled=live;
            buttons["Power"].IsEnabled=free;
            buttons["Restart"].IsEnabled=free && live;
            buttons["startup"].IsEnabled=!acting && (status.S("startup")=="on" || status.S("startup")=="off");
            buttons["ShareToggle"].IsEnabled=free && (live || status.B("sharing"));
            buttons["Copy"].IsEnabled=remote && free;
            buttons["PublicCheck"].IsEnabled=remote && free && !testing;
            buttons["gpu"].IsEnabled=buttons["learn"].IsEnabled=free && (live || !managed);
        }
        void Toggle(string id,bool active) {
            buttons[id].Tag=active?"on":"off";
            AutomationProperties.SetHelpText(buttons[id],active?"켜짐":"꺼짐");
        }
        void Summary(string title,string description,string tone) {
            Text("Headline").Text=title;Text("Subtitle").Text=description;Text("Subtitle").ToolTip=description;
            Get<System.Windows.Shapes.Ellipse>("Light").Fill=Paint(tone);
            Get<Border>("LightRing").Background=Paint(tone==Teal?"#D8F6EB":tone==Red?"#FDE6EA":tone==Amber?"#FFEFCD":"#E3ECF7");
        }
        void Draw() {
            Data d=status;
            bool live=d.B("live"), managed=d.B("supervisor"), gpu=d.S("gpu")=="ready";
            bool on=d.B("sharing"), linked=d.B("tunnel"), active=d.B("repair_learning");
            bool cpu=!d.B("gpu_enabled"), configured=d.B("training_enabled");
            bool recovery=d.S("pipeline")=="verification_recovery";
            bool loading=!cpu && (d.S("gpu")=="loading" || d.S("gpu")=="cold");
            string auto=d.S("startup");
            string limited=managed?"확인 중":"꺼짐";
            string db=d.S("mode")=="supabase"?"Supabase · PostgreSQL":d.S("mode")=="sqlite"?"SQLite · 로컬 저장":"외부 데이터베이스";
            Toggle("ShareToggle",on);Toggle("startup",auto=="on");Toggle("gpu",!cpu);Toggle("learn",configured);
            prefs["startup"].Text=auto=="blocked"?"Windows 시작 앱에서 허용해 주세요":auto=="on"?"Windows 로그인 후 서비스 시작":auto=="off"?"다음 로그인 시 직접 시작":"시작 바로가기 확인 필요";
            prefs["gpu"].Text=cpu?"규칙과 복구 사례로 제안":"메모리 부족 시 CPU 모드 사용";
            prefs["learn"].Text=configured?"동의한 검증 사례만 반영":"새 개선 사례 학습 중지";
            Text("PowerLabel").Text=managed?"전체 끄기":"전체 켜기";
            buttons["Power"].Background=Paint(managed?"#FFF5F5":"#145ACB");
            buttons["Power"].Foreground=Paint(managed?Red:"#FFFFFF");
            buttons["Power"].BorderBrush=Paint(managed?"#EDC6CA":Blue);
            bool dbOk=live && d.B("storage");
            rows["api"].Set(live?"연결됨":limited,d.S("url").Replace("http://","")+(live?"  ·  응답 정상":""),live?Teal:Muted);
            rows["db"].Set(!live?limited:dbOk?"연결됨":"점검 필요",db+(live && !dbOk?" · 저장소 연결 오류":""),live?(dbOk?Teal:Red):Muted);
            bool verified=checks!=null && checks.B("recovery") && checks.B("routing");
            foreach(string id in new[]{"router","recovery"}) {
                string k=id=="router"?"routing":"recovery";
                bool ok=checks!=null && checks.B(k);
                if(checking || checks==null) rows[id].Set(checking?"검사 중":"미확인",checking?"예제 기판으로 동작 확인 중":"다시 점검을 눌러 주세요",Muted);
                else if(!live) rows[id].Set(limited,"독립 점검 "+(ok?"통과":"실패")+"  ·  "+lastCheck.ToString("HH:mm"),ok?Muted:Red);
                else rows[id].Set(ok?(id=="router"?"검산 통과":"진단 통과"):"오류",checks.S(k+"_detail")+"  ·  "+lastCheck.ToString("HH:mm"),ok?Teal:Red);
            }
            string gpuDetail=gpu?d.S("device").Replace("NVIDIA GeForce ","")+"  ·  복구 진단":cpu?"CPU 모드 선택":"GPU 연결 및 모델 준비";
            if(live && !gpu && !loading && !cpu) gpuDetail="CPU 모드 · GPU 여유 메모리 확인";
            if(!live) gpuDetail=cpu?"CPU 모드 선택":"서버를 시작하면 모델을 불러옵니다.";
            if(d.S("gpu")=="lost")gpuDetail="모델 프로세스 종료 · 다시 불러오기 필요";
            rows["qwen"].Set(!live?limited:gpu?"실행 중":loading?"준비 중":cpu?"꺼짐":"확인 필요",gpuDetail,
                !live||cpu?Muted:gpu?Teal:loading?Blue:Amber);
            bool mismatch=live && (!recovery || configured!=active);
            string trainInfo=!live?"서버 연결 후 사례 수 확인":!recovery?"서버의 검증·복구 버전 확인":
                mismatch?"설정과 서버 상태가 다릅니다. 다시 불러오세요.":
                "저장한 사례 "+d.N("boards")+"건  ·  "+(active?"개선 확인 후 반영":"새 학습 중지");
            rows["learn"].Set(!live?limited:mismatch?"확인 필요":active?"사용 중":"꺼짐",
                trainInfo,mismatch?Amber:active?Teal:Muted);
            if(verifiedHost!=d.S("host")) remoteResult="";
            Text("ShareText").Text=!on?"외부 공유 꺼짐":!linked?"Cloudflare 연결 대기 중":remoteResult!=""?remoteResult:"Cloudflare 터널 연결됨";
            Text("ShareText").Foreground=Paint(!linked?Muted:remoteResult.Contains("실패")?Red:Teal);
            Text("Host").Text=linked?d.S("host"):on?"연결되면 새 주소가 표시됩니다.":"이 PC에서만 사용할 수 있습니다.";
            Text("Host").ToolTip=Text("Host").Text;
            TimeSpan up=TimeSpan.FromSeconds(d.N("uptime"));
            string duration=up.TotalHours>=1?(int)up.TotalHours+"시간 "+up.Minutes+"분":up.TotalMinutes>=1?up.Minutes+"분":up.Seconds+"초";
            string work=d.N("jobs")<0?"":"    ·    처리 및 대기 "+d.N("jobs")+"건";
            string sub="서버 가동 "+duration+work+"    ·    "+(linked?"팀 공유 중":on?"공유 연결 중":"로컬 전용");
            bool issue=!dbOk || (!gpu && !cpu && !loading) || (checks!=null && !verified) || (on&&!linked)
                || mismatch || remoteResult.Contains("실패");
            if(d.B("foreign")) Summary("서버 확인 필요","다른 인스턴스 또는 서비스 시작 중입니다. 잠시 후 다시 확인하세요.",Amber);
            else if(d.B("stopping")) Summary("종료 중","진행 중인 작업을 정리하고 있습니다.",Amber);
            else if(d.B("reloading")) Summary("다시 불러오는 중","새 설정을 적용하고 있습니다.",Blue);
            else if(!managed) Summary("서비스 꺼짐",auto=="on"?"전체 켜기를 누르거나 Windows에 다시 로그인하면 시작됩니다.":"전체 켜기를 누르면 이 PC에서 작업실을 시작합니다.",Muted);
            else if(!live) Summary("서버 응답 대기 중","시작이 지연되면 로그 폴더에서 supervisor.log를 확인하세요.",Amber);
            else if(loading) Summary("Qwen 준비 중",sub,Blue);
            else if(issue) Summary("일부 모듈 확인 필요",sub,Amber);
            else Summary(d.N("jobs")>0?"작업 처리 중":"서비스 실행 중",sub,Teal);
            LockControls();
        }
        async void Refresh() {
            if(probing || closed)return;
            probing=true;
            try {
                Data next=Decode(await Run("monitor",12));
                if(closed)return;
                next["startup"]=await Task.Run(()=>{WorkerState(next);return AutoState();});
                status=next;failCount=0;
                Text("RefreshTime").Text="5초 간격   ·   "+DateTime.Now.ToString("HH:mm:ss")+" 확인";
                if(!acting && DateTime.Now>noteUntil) Note(DefaultHint,Muted,0);
                if(checks==null || lastWorker!=next.N("worker") || (DateTime.Now-lastCheck).TotalMinutes>=10){
                    lastWorker=next.N("worker");Engine(false);
                }
                Draw();
            } catch(Exception ex) {
                failCount++;
                Summary("상태 조회 실패","마지막 표시 정보가 오래됐을 수 있습니다. 설정과 실행 환경을 확인하세요.",Red);
                Note(ex.Message,Red);LockControls();
            } finally { probing=false; }
        }
        async void Engine(bool manual){
            if(checking||closed)return;
            checking=true;Text("CheckLabel").Text="점검 중";LockControls();
            if(manual) Note("예제 기판에서 복구 제안과 배선 검산을 점검하고 있습니다.",Blue);
            if(status!=null) Draw();
            try { checks=Decode(await Run("engine_check",60)); }
            catch {checks=new Data{{"recovery_detail","진단 실행 오류"},{"routing_detail","진단 실행 오류"}};}
            finally{
                lastCheck=DateTime.Now; checking=false;
                Text("CheckLabel").Text="다시 점검";
            bool ok=checks!=null && checks.B("routing") && checks.B("recovery");
            if(manual || !ok) Note(ok?"미연결 진단과 예제 배선의 이중 검산을 통과했습니다.":"배선기 또는 복구 진단 모듈을 확인하세요.",ok?Teal:Red);
                if(status!=null)Draw();
                LockControls();
            }
        }
        bool Confirm(string title,string body) {
            return MessageBox.Show(win,body,title,MessageBoxButton.YesNo,MessageBoxImage.Question,MessageBoxResult.No)==MessageBoxResult.Yes;
        }
        void Open(string path) { Process.Start(new ProcessStartInfo(path) {UseShellExecute=true}); }
        async void Click(string id) {
            try {
                if(id=="Logs"){Open(Path.Combine(Root,@"runtime\logs"));return;}
                if(id=="Check"){Refresh();Engine(true);return;}
                Data d=status;
                if(d==null)return;
                if(id=="OpenSite"){Open(d.S("url"));return;}
                if(id=="Copy") {
                    string url=await Run("monitor copy",5);
                    if(!url.StartsWith("https://"+d.S("host")+"/join/"))throw new Exception("주소가 변경됐습니다. 다시 확인해 주세요.");
                    Clipboard.SetText(url);Note("초대 링크 전체를 복사했습니다. 팀 안에서만 공유하세요.",Teal);
                    return;
                }
                if(id=="PublicCheck"){
                    testing=true;LockControls();buttons[id].Content="접속 확인 중";
                    try {
                        Data check=Decode(await Run("monitor public",22));
                        verifiedHost=d.S("host");remoteResult=check.B("ok")?"외부 접속 확인  ·  "+DateTime.Now.ToString("HH:mm"):"외부 접속 확인 실패";
                        Note(check.S("description"),check.B("ok")?Teal:Red);
                    } finally {testing=false;buttons[id].Content="외부 접속 확인";Draw();}
                    return;
                }
                if(acting)return;
                string action="",busy="",done="",confirm="";
                bool live=d.B("live");
                switch(id){
                    case "Power":
                        if(d.B("supervisor")){
                            action="stop";busy="작업과 연결을 정리하고 있습니다.";done="서버와 외부 공유를 종료했습니다. 저장한 기록은 유지됩니다.";
                            confirm="서버, 모델과 팀 공유를 모두 끌까요?\n\n기존 초대 링크는 닫힙니다. 진행 중인 계산은 마친 뒤 종료합니다. 로그인 자동 실행 설정은 유지됩니다.";
                        } else {
                            action="start";busy="저장소와 작업실을 시작합니다.";done="서버를 시작했습니다. 모델이 준비될 때까지 잠시 기다려 주세요.";
                            if(d.B("sharing"))confirm="저장된 팀 공유 설정도 함께 켜집니다. 시작할까요?";
                        }
                        break;
                    case "Restart":
                        action="reload";busy="웹 서버와 모델을 다시 불러오고 있습니다.";done="모듈을 다시 불러왔습니다. 모델 준비 상태를 확인하세요.";
                        confirm="웹 서버와 모델을 다시 불러올까요?\n\n진행 중인 계산을 마친 후 잠시 접속이 중단됩니다. 팀 공유 설정은 유지됩니다.";break;
                    case "ShareToggle":
                        bool share=!d.B("sharing");action=share?"share":"unshare";
                        busy=share?"새 초대 링크를 발급하고 있습니다.":"외부 연결을 해제하고 있습니다.";
                        done=share?"팀 공유가 켜졌습니다. 새 링크를 복사해 전달하세요.":"팀 공유를 껐습니다. 이 PC에서는 계속 사용할 수 있습니다.";
                        confirm=share?"외부 팀 공유를 켤까요?\n\n새 초대 링크를 가진 사람은 로그인 없이 접속할 수 있습니다.":"팀 공유를 끌까요?\n\n현재 초대 링크가 중단됩니다. 다시 켜면 새 주소가 발급됩니다.";break;
                    case "startup":
                        bool enable=d.S("startup")!="on"; action=enable?"enable-autostart":"disable-autostart";
                        busy="로그인 설정을 변경하고 있습니다.";done=enable?"로그인 자동 실행을 켰습니다.":"자동 실행을 껐습니다. 실행 중인 서버는 유지됩니다.";break;
                    case "gpu":case "learn":
                        bool gpu=id=="gpu";bool next=!d.B(gpu?"gpu_enabled":"training_enabled");
                        action=(gpu?"gpu":"training")+(next?"-on":"-off");
                        busy="설정을 저장하고 있습니다.";done="설정을 적용했습니다.";
                        confirm=(gpu?(next?"Qwen GPU 사용을 켤까요?":"Qwen을 끄고 CPU 모드로 바꿀까요?\n복구 사례 학습 설정은 유지됩니다."):
                           (next?"복구 사례 학습을 켤까요?\n사용자가 동의한 검증된 개선 사례만 반영합니다.":"복구 사례 학습을 끌까요?\n이미 저장한 사례는 유지됩니다."))
                           +(live?"\n\n설정 적용 중 작업실 연결이 잠시 중단됩니다.":"\n\n다음 시작 시 설정이 적용됩니다.");
                        break;
                }
                if(action=="")return;
                if(confirm!="" && !Confirm("RDL Studio · 실행 확인",confirm))return;
                acting=true;LockControls();Note(busy,Blue,300);
                try {await Run("control "+action,420);Note(done,Teal,13);}
                finally {acting=false;Refresh();LockControls();}
            } catch(Exception ex){Note(ex.Message,Red,20);}
        }
        [System.Runtime.InteropServices.DllImport("user32.dll")] static extern bool ShowWindowAsync(IntPtr h,int mode);
        [System.Runtime.InteropServices.DllImport("user32.dll")] static extern bool SetForegroundWindow(IntPtr h);
        [STAThread]
        public static void Main(){
            bool first;
            using(Mutex mutex=new Mutex(true,@"Local\RDLStudioDesktopPanel",out first)){
                if(!first){
                    Process current=Process.GetCurrentProcess();
                    foreach(Process p in Process.GetProcessesByName(current.ProcessName)){
                        if(p.Id!=current.Id && p.MainWindowHandle!=IntPtr.Zero){
                            ShowWindowAsync(p.MainWindowHandle,9);SetForegroundWindow(p.MainWindowHandle);break;
                        }
                    }
                    return;
                }
                try {
                    Application app=new Application();
                    Window panel=new Manager().Create();
                    app.Run(panel);
                } catch (Exception ex) {
                    string logs=Path.Combine(Root,@"runtime\logs");
                    Directory.CreateDirectory(logs);
                    File.AppendAllText(Path.Combine(logs,"desktop.log"),DateTime.Now+Environment.NewLine+ex+Environment.NewLine);
                    MessageBox.Show("관리 화면을 열 수 없습니다. runtime/logs/desktop.log를 확인하세요.","RDL Studio");
                }
            }
        }
    }
}
