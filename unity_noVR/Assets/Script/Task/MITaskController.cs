using System;
using System.Collections;
using System.Collections.Generic;
using TMPro;
using UnityEngine;
using UnityEngine.UI;

// MI task scene of the biased-feedback experiment (standard calibration, bias and washout runs all use it;
// Python decides which phase a run is, which model is live and whether labels are flipped).
//
// Screen (Aden's sketch 2026-12-15): a solid white vertical bar in the centre is the fixation point and is
// always on (it replaces the white fixation cross).
// Only the centre stimulus is drawn here; the scene's own background stays visible (no full-screen panel).
// All shapes are solid (no outlines) and the triangles touch the bar. The look follows the sabers: white, blue,
// green and red shapes glow (soft halo in their own colour); the grey triangles do not. Colours follow the
// role, not the side (left and right look the same). The white bar and two dark grey triangles are always on.
// One trial:
//   -> CUE     : the cued side's triangle turns white for cueDuration (bar + triangle = white arrow)
//   -> START   : the cue turns grey again (MI go signal) for miDuration; the leading side fills with
//                chargeColor from the bar outwards by BrainVote.ChargeMargin of the predictions received since
//                START: empty at START, grows as they arrive, then = the vote's weighted lead once the
//                100-prediction window holds only MI predictions (nothing shows right / wrong)
//   -> vote    : BrainVote.IsLeft on the last 100 predictions (same rule as AutoSaber) -> CUT / WRONG_CUT
//   -> RESULT  : for resultDuration the DECODED side's triangle and the bar turn the same colour:
//                green = success, red = fail (on a fail the filled triangle points where the decoder went);
//                bar + triangle read as one arrow; the other side stays grey (resultShowOtherSide = false
//                hides it)
//   -> END     : bar + grey triangles for a random restMin..restMax
// Markers to Python (Unity clock, unix seconds):
//   Trial N CUE: t LABEL: x | Trial N START: t LABEL: x MODE: Task | Trial N CUT|WRONG_CUT: t | Trial N RESULT: t OK: 0/1
//   Trial N END: t LABEL: x ; once per run: TASK_ORDER: seed=S 0,1,...
// LABEL / predictions: 0 = right hand, 1 = left hand. START = MI onset, so Python's training window (START + 0..4 s) is the MI period.
//
// Screen objects: made once with "建立畫面物件" in this component's ⋮ menu (Editor/MITaskScreenBuilder.cs)
// and saved in the scene, so they can be moved and resized in the Scene view:
//   MITaskCanvas ▸ Glow, Stimulus ▸ (Bar, RightTriangle ▸ Fill, LeftTriangle ▸ Fill), Info
// Position and size come from these objects; colours, glow and timing from this component (the colours change
// with every screen, so the objects' own colours are overwritten). The halos are generated in Glow (drawn below
// the shapes, not saved, hidden in edit mode); they follow their shapes and are redrawn when a shape's size or
// glowRadius changes. In edit mode the screen chosen in previewScreen is painted on the objects; the task itself
// runs only in Play. The scene also needs the existing TCP_Client, GameManager and SceneLoaderManager objects.
[ExecuteAlways]  // edit mode: paints one preview screen (see previewScreen) and keeps the halos on the shapes
public class MITaskController : MonoBehaviour
{
    public enum PreviewScreen { Rest, Cue, MI, Success, Fail }

    [Header("Trials")]
    public int trialsPerHand = 24;
    public int maxSameInRow = 3;

    [Header("Timing (seconds)")]
    public float startDelay = 3f;      // bar + grey triangles before the first trial
    public float cueDuration = 1f;
    public float miDuration = 4f;      // START -> vote; keep at 4 (Python trains on START + 0..4 s)
    public float resultDuration = 1f;
    public float restMin = 2f;
    public float restMax = 3f;
    public float endDelay = 3f;        // after the last trial, then back to the lobby
    public bool autoReturnToLobby = true;

    [Header("Look")]
    public Color barColor = Color.white;                             // solid fixation bar
    public Color cueColor = Color.white;                             // cue triangle
    public Color idleColor = new Color(0.25f, 0.25f, 0.25f, 1f);    // triangles when not cue / charge / result
    public Color chargeColor = new Color(0.00f, 0.75f, 1.00f, 1f);  // saber blue charging fill during MI
    public Color successColor = new Color(0.25f, 0.62f, 0.30f, 1f);  // relative luminance ~0.52
    public Color failColor = new Color(1.00f, 0.35f, 0.35f, 1f);     // relative luminance ~0.49
    public float arrowUpdateInterval = 0.1f;
    public bool resultShowOtherSide = true;

    [Header("Glow (saber look)")]
    public bool glow = true;
    public float glowRadius = 10f;                // halo width in pixels at 1920 x 1080
    [Range(0f, 1f)] public float glowStrength = 0.35f;  // halo opacity next to the shape

    [Header("Screen objects (made by 建立畫面物件; move / resize them in the Scene)")]
    public Image bar;
    public Image rightTriangle;
    public Image rightFill;       // child of rightTriangle, Filled from the bar outwards
    public Image leftTriangle;    // mirrored (scale x = -1)
    public Image leftFill;
    public RectTransform glowLayer;  // generated halos; drawn before (below) the shapes
    public TextMeshProUGUI infoText;  // "Done" after the last trial

    [Header("Edit-mode preview (not used in Play)")]
    public PreviewScreen previewScreen = PreviewScreen.MI;
    public bool previewLeft = true;                    // cue side / decoded side shown in the preview
    [Range(0f, 1f)] public float previewCharge = 0.4f;  // fill of the leading side in the MI preview

    // one generated halo: follows its shape, redrawn when the shape's size or glowRadius changes
    private class Halo
    {
        public Image image;
        public RectTransform shape;
        public bool triangle;
        public Sprite sprite;
        public Vector2 size;
        public float radius = -1f;  // < 0: not drawn yet
    }

    private TCP_Client tcp;
    private GameManager gm;
    private Halo barHalo;
    // index 0 = right, 1 = left (= label coding)
    private readonly Halo[] baseHalo = new Halo[2], fillHalo = new Halo[2];
    private readonly List<Halo> halos = new List<Halo>();
    private bool paused = false;
    private bool showArrow = false;
    private float arrowTimer = 0f;
    private System.Random rng;
    private List<int> order;
    private int seed;
    private long startCount;  // TCP_Client.receivedCount at START of the current trial

    void Start()
    {
        if (!Application.isPlaying) return;
        if (!HasScreen())
        {
            Debug.LogError("[MITask] 找不到畫面物件：在 MITaskController 元件的 ⋮ 選單按「建立畫面物件」，"
                + "再存場景。");
            enabled = false;
            return;
        }
        tcp = TCP_Client.instance;
        gm = GameManager.instance;
        if (gm != null)
        {
            gm.onGameStopCallback += Pause;   // ESC (GameManager.TogglePause) -> stop before the next trial
            gm.onGameStartCallback += Resume;
        }
        BuildGlow();
        infoText.enabled = false;
        seed = Environment.TickCount & 0x7fffffff;
        rng = new System.Random(seed);
        order = MakeOrder(trialsPerHand, maxSameInRow, rng);
        StartCoroutine(RunTask());
    }

    // Halo objects are only created or destroyed outside enable / disable (Unity refuses to destroy objects
    // while they are being activated or deactivated): in Start, and in edit mode right after OnEnable /
    // OnValidate. OnDisable only hides them and frees their textures.
    void OnDisable()
    {
        ReleaseHalos();
    }

    void OnDestroy()
    {
        if (gm != null)
        {
            gm.onGameStopCallback -= Pause;
            gm.onGameStartCallback -= Resume;
        }
    }

    void Pause() { paused = true; }
    void Resume() { paused = false; }

    void Update()
    {
        if (!showArrow) return;
        arrowTimer += Time.deltaTime;
        if (arrowTimer < arrowUpdateInterval) return;
        arrowTimer = 0f;
        SetCharge(BrainVote.ChargeMargin(SinceStart(), Config.PredictionHistoryLength));
    }

    void LateUpdate()
    {
        SyncGlow();  // edit mode: runs when something in the scene changed, e.g. a shape was dragged
    }

    bool HasScreen()
    {
        return bar != null && rightTriangle != null && rightFill != null && leftTriangle != null
            && leftFill != null && glowLayer != null && infoText != null;
    }

    Image Base(int i) { return i == 1 ? leftTriangle : rightTriangle; }
    Image Fill(int i) { return i == 1 ? leftFill : rightFill; }

    // ---------------- edit-mode preview ----------------
#if UNITY_EDITOR
    void OnEnable()
    {
        if (!Application.isPlaying) RefreshLater();
    }

    void OnValidate()
    {
        if (!Application.isPlaying) RefreshLater();  // Inspector edits show at once
    }

    void RefreshLater()
    {
        UnityEditor.EditorApplication.delayCall += () =>
        {
            if (this != null && isActiveAndEnabled && !Application.isPlaying) RefreshPreview();
        };
    }
#endif

    // edit mode: rebuild the halos and paint the screen chosen in previewScreen (also called by the builder)
    public void RefreshPreview()
    {
        if (!HasScreen())
        {
            ReleaseHalos();  // e.g. the screen objects were deleted or the build was undone
            return;
        }
        BuildGlow();
        infoText.enabled = false;
        int side = previewLeft ? 1 : 0;
        switch (previewScreen)
        {
            case PreviewScreen.Rest: ShowIdle(-1); break;
            case PreviewScreen.Cue: ShowIdle(side); break;
            case PreviewScreen.MI:
                ShowIdle(-1);
                SetCharge(previewLeft ? previewCharge : -previewCharge);
                break;
            case PreviewScreen.Success: ShowResult(side, successColor); break;
            case PreviewScreen.Fail: ShowResult(side, failColor); break;
        }
    }

    // ---------------- trial order ----------------
    // 24 left + 24 right, shuffled, at most maxSameInRow in a row (rejection sampling, then a constructive fallback)
    public static List<int> MakeOrder(int perHand, int maxRun, System.Random r)
    {
        for (int attempt = 0; attempt < 10000; attempt++)
        {
            var list = new List<int>();
            for (int i = 0; i < perHand; i++) { list.Add(0); list.Add(1); }
            for (int i = list.Count - 1; i > 0; i--)
            {
                int j = r.Next(i + 1);
                int t = list[i]; list[i] = list[j]; list[j] = t;
            }
            if (MaxRun(list) <= maxRun) return list;
        }
        var alt = new List<int>();
        for (int i = 0; i < perHand; i++) { alt.Add(i % 2); alt.Add(1 - i % 2); }
        return alt;
    }

    static int MaxRun(List<int> list)
    {
        int best = 0, run = 0;
        for (int i = 0; i < list.Count; i++)
        {
            run = (i > 0 && list[i] == list[i - 1]) ? run + 1 : 1;
            if (run > best) best = run;
        }
        return best;
    }

    // ---------------- task ----------------
    IEnumerator RunTask()
    {
        Send($"TASK_ORDER: seed={seed} " + string.Join(",", order));
        ShowIdle(-1);
        yield return new WaitForSeconds(startDelay);
        for (int trial = 0; trial < order.Count; trial++)
        {
            while (paused) yield return null;
            int label = order[trial];

            // cue: the cued side's triangle turns white (label 0 = right = index 0, 1 = left = index 1)
            ShowIdle(label);
            Send($"Trial {trial} CUE: {Now()} LABEL: {label}");
            yield return new WaitForSeconds(cueDuration);

            // MI: cue back to grey, charging fill on the leading side
            ShowIdle(-1);
            Send($"Trial {trial} START: {Now()} LABEL: {label} MODE: Task");
            float miStart = Time.realtimeSinceStartup;
            startCount = ReceivedCount();
            arrowTimer = arrowUpdateInterval;
            showArrow = true;
            while (Time.realtimeSinceStartup - miStart < miDuration) yield return null;

            // vote (same rule as AutoSaber)
            bool left = BrainVote.IsLeft(History());
            bool ok = (left && label == 1) || (!left && label == 0);
            showArrow = false;
            Send($"Trial {trial} {(ok ? "CUT" : "WRONG_CUT")}: {Now()}");
            ShowResult(left ? 1 : 0, ok ? successColor : failColor);
            string resultTs = Now();
            yield return new WaitForSeconds(0.05f);  // separate TCP writes so Python does not receive two markers glued together
            Send($"Trial {trial} RESULT: {resultTs} OK: {(ok ? 1 : 0)}");
            yield return new WaitForSeconds(Mathf.Max(0f, resultDuration - 0.05f));

            // rest: bar + grey triangles
            ShowIdle(-1);
            Send($"Trial {trial} END: {Now()} LABEL: {label}");
            yield return new WaitForSeconds(Mathf.Lerp(restMin, restMax, (float)rng.NextDouble()));
        }
        infoText.text = "Done";
        infoText.enabled = true;
        yield return new WaitForSeconds(endDelay);
        if (autoReturnToLobby && SceneLoaderManager.instance != null) SceneLoaderManager.instance.LoadLobbyScene();
    }

    int[] History()
    {
        if (tcp == null) return new int[0];
        lock (tcp.valueHistory) { return tcp.valueHistory.ToArray(); }
    }

    long ReceivedCount()
    {
        if (tcp == null) return 0;
        lock (tcp.valueHistory) { return tcp.receivedCount; }
    }

    // the predictions received since START (at most the history length), oldest first
    int[] SinceStart()
    {
        if (tcp == null) return new int[0];
        lock (tcp.valueHistory)
        {
            int[] all = tcp.valueHistory.ToArray();
            int k = (int)Math.Min(tcp.receivedCount - startCount, all.Length);
            int[] recent = new int[Math.Max(0, k)];
            Array.Copy(all, all.Length - recent.Length, recent, 0, recent.Length);
            return recent;
        }
    }

    void Send(string msg)
    {
        if (tcp != null) tcp.send_string_to_python(msg);
        Debug.Log("[MITask] " + msg);
    }

    static string Now()
    {
        return Timer.GetUnixTimestamp().ToString("F3", System.Globalization.CultureInfo.InvariantCulture);
    }

    // ---------------- screen ----------------
    // Every shape has a halo behind it (the saber-like glow) in the shape's colour at alpha glowStrength.
    void Paint(Image shape, Halo halo, bool on, Color c, bool glowing)
    {
        shape.enabled = on;
        shape.color = c;
        if (halo == null || halo.image == null) return;
        halo.image.enabled = on && glowing && glow;
        halo.image.color = new Color(c.r, c.g, c.b, glowStrength);
    }

    // fill = part of triangle i from the bar outwards; its halo is cut at the same place
    void SetFill(int i, float fill)
    {
        Fill(i).fillAmount = fill;
        if (fillHalo[i] == null || fillHalo[i].image == null) return;
        float w = Fill(i).rectTransform.rect.width;
        float total = Mathf.Max(1e-3f, w + 2f * glowRadius);
        fillHalo[i].image.fillAmount = fill >= 1f ? 1f : (glowRadius + fill * w) / total;
    }

    // both triangles grey, except side `cue` (0 = right, 1 = left) in glowing white; -1 = no cue. No fill,
    // white bar.
    void ShowIdle(int cue)
    {
        for (int i = 0; i < 2; i++)
        {
            Paint(Base(i), baseHalo[i], true, i == cue ? cueColor : idleColor, i == cue);
            Paint(Fill(i), fillHalo[i], false, chargeColor, true);
        }
        Paint(bar, barHalo, true, barColor, true);
    }

    // lead: -1..1, > 0 = left ahead (BrainVote.ChargeMargin). Only the leading side fills, from the bar outwards, by
    // |lead|: 0 -> both empty, 1 -> full.
    void SetCharge(float lead)
    {
        float margin = Mathf.Abs(lead);
        int side = lead >= 0f ? 1 : 0;
        for (int i = 0; i < 2; i++)
        {
            Paint(Fill(i), fillHalo[i], i == side && margin > 0.005f, chargeColor, true);
            SetFill(i, i == side ? margin : 0f);
        }
    }

    // decoded side: triangle + bar in the result colour; other side: grey triangle
    void ShowResult(int decodedSide, Color c)
    {
        for (int i = 0; i < 2; i++)
        {
            Paint(Base(i), baseHalo[i], resultShowOtherSide && i != decodedSide, idleColor, false);
            Paint(Fill(i), fillHalo[i], i == decodedSide, c, true);
            SetFill(i, 1f);
        }
        Paint(bar, barHalo, true, c, true);
    }

    // ---------------- glow ----------------
    // Everything in glowLayer belongs to this script: it is cleared and rebuilt here. Draw order inside it: bar
    // halo, then each side's base and fill halo (all below the shapes, as glowLayer comes before Stimulus).
    void BuildGlow()
    {
        ReleaseHalos();
        for (int k = glowLayer.childCount - 1; k >= 0; k--) Kill(glowLayer.GetChild(k).gameObject);
        barHalo = AddHalo("BarGlow", bar, false, false);
        for (int i = 0; i < 2; i++)
        {
            string side = i == 1 ? "Left" : "Right";
            baseHalo[i] = AddHalo(side + "TriangleGlow", Base(i), true, false);
            fillHalo[i] = AddHalo(side + "FillGlow", Fill(i), true, true);
        }
        SyncGlow();
    }

    // hide the halos and free their textures (the halo objects stay until the next BuildGlow)
    void ReleaseHalos()
    {
        foreach (Halo h in halos)
        {
            if (h.image != null)
            {
                h.image.enabled = false;
                h.image.sprite = null;
            }
            FreeSprite(h);
        }
        halos.Clear();
    }

    Halo AddHalo(string name, Image shape, bool triangle, bool filled)
    {
        GameObject go = new GameObject(name, typeof(RectTransform), typeof(Image));
        if (!Application.isPlaying) go.hideFlags = HideFlags.HideAndDontSave;
        go.transform.SetParent(glowLayer, false);
        Image img = go.GetComponent<Image>();
        img.raycastTarget = false;
        img.enabled = false;
        if (filled)
        {
            img.type = Image.Type.Filled;
            img.fillMethod = Image.FillMethod.Horizontal;
            img.fillOrigin = (int)Image.OriginHorizontal.Left;
            img.fillAmount = 0f;
        }
        Halo h = new Halo { image = img, shape = shape.rectTransform, triangle = triangle };
        halos.Add(h);
        return h;
    }

    // put each halo on its shape: same centre, same scale (incl. mirroring), shape size + glowRadius on every side
    void SyncGlow()
    {
        if (glowLayer == null || halos.Count == 0) return;
        Vector3 layerScale = glowLayer.lossyScale;
        bool laidOut = Mathf.Abs(layerScale.x) > 1e-6f && Mathf.Abs(layerScale.y) > 1e-6f;  // canvas has a size
        foreach (Halo h in halos)
        {
            if (h.image == null || h.shape == null) continue;
            Vector2 size = h.shape.rect.size;
            if (h.radius < 0f || size != h.size || glowRadius != h.radius) Redraw(h, size);
            if (!laidOut) continue;
            RectTransform rt = h.image.rectTransform;
            Vector3 centre = h.shape.TransformPoint(h.shape.rect.center);
            Vector3 s = h.shape.lossyScale;
            Vector3 scale = new Vector3(s.x / layerScale.x, s.y / layerScale.y, 1f);
            Vector2 haloSize = size + 2f * glowRadius * Vector2.one;
            // set only on a real change: every set counts as a scene change and makes the editor update again
            if ((rt.position - centre).sqrMagnitude > 1e-4f) rt.position = centre;
            if ((rt.localScale - scale).sqrMagnitude > 1e-8f) rt.localScale = scale;
            if ((rt.sizeDelta - haloSize).sqrMagnitude > 1e-4f) rt.sizeDelta = haloSize;
        }
    }

    void Redraw(Halo h, Vector2 size)
    {
        FreeSprite(h);
        h.sprite = HaloSprite(size, glowRadius, h.triangle);
        if (!Application.isPlaying) h.sprite.texture.hideFlags = h.sprite.hideFlags = HideFlags.DontSave;
        h.image.sprite = h.sprite;
        h.size = size;
        h.radius = glowRadius;
    }

    static void FreeSprite(Halo h)
    {
        if (h.sprite == null) return;
        Kill(h.sprite.texture);
        Kill(h.sprite);
        h.sprite = null;
    }

    static void Kill(UnityEngine.Object o)
    {
        if (o == null) return;
        if (Application.isPlaying) Destroy(o);
        else DestroyImmediate(o);
    }

    // soft halo for the glow: alpha 1 on the shape, Gaussian fall-off outside it (sigma = radius / 2). The shape
    // (a rectangle, or a right-pointing triangle like the triangle sprite: base on the left edge, apex at the
    // middle of the right edge) of `size` sits `radius` in from every edge.
    static Sprite HaloSprite(Vector2 size, float radius, bool triangle)
    {
        int w = Mathf.Max(1, Mathf.CeilToInt(size.x + 2f * radius));
        int h = Mathf.Max(1, Mathf.CeilToInt(size.y + 2f * radius));
        Texture2D tex = new Texture2D(w, h, TextureFormat.RGBA32, false);
        tex.wrapMode = TextureWrapMode.Clamp;
        Vector2 lo = new Vector2(radius, radius), hi = lo + size;
        Vector2 a = lo, b = new Vector2(lo.x, hi.y), c = new Vector2(hi.x, (lo.y + hi.y) / 2f);
        float sigma = Mathf.Max(1f, radius / 2f);
        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w; x++)
            {
                Vector2 p = new Vector2(x + 0.5f, y + 0.5f);
                float d = triangle ? OutsideTriangle(p, a, b, c) : OutsideRect(p, lo, hi);
                tex.SetPixel(x, y, new Color(1f, 1f, 1f, Mathf.Exp(-0.5f * (d / sigma) * (d / sigma))));
            }
        }
        tex.Apply();
        return Sprite.Create(tex, new Rect(0, 0, w, h), new Vector2(0.5f, 0.5f));
    }

    // 0 inside the rectangle lo..hi, else the distance to it
    static float OutsideRect(Vector2 p, Vector2 lo, Vector2 hi)
    {
        float dx = Mathf.Max(Mathf.Max(lo.x - p.x, p.x - hi.x), 0f);
        float dy = Mathf.Max(Mathf.Max(lo.y - p.y, p.y - hi.y), 0f);
        return Mathf.Sqrt(dx * dx + dy * dy);
    }

    // 0 inside the triangle abc, else the distance to its nearest edge
    static float OutsideTriangle(Vector2 p, Vector2 a, Vector2 b, Vector2 c)
    {
        float s1 = Cross(b - a, p - a), s2 = Cross(c - b, p - b), s3 = Cross(a - c, p - c);
        if ((s1 >= 0f && s2 >= 0f && s3 >= 0f) || (s1 <= 0f && s2 <= 0f && s3 <= 0f)) return 0f;
        return Mathf.Min(SegmentDistance(p, a, b), Mathf.Min(SegmentDistance(p, b, c), SegmentDistance(p, c, a)));
    }

    static float Cross(Vector2 u, Vector2 v)
    {
        return u.x * v.y - u.y * v.x;
    }

    static float SegmentDistance(Vector2 p, Vector2 a, Vector2 b)
    {
        Vector2 ab = b - a;
        float t = Mathf.Clamp01(Vector2.Dot(p - a, ab) / Vector2.Dot(ab, ab));
        return (p - (a + t * ab)).magnitude;
    }
}
