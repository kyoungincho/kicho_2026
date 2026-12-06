(function () {
  const $ = (id) => document.getElementById(id);

  const els = {
    payout: $("payout"),
    ticketCost: $("ticketCost"),
    gameAName: $("gameAName"),
    gameBName: $("gameBName"),
    oddsA: $("oddsA"),
    oddsB: $("oddsB"),
    floorAmount: $("floorAmount"),
    insureAmount: $("insureAmount"),
    floorControls: $("floorControls"),
    insureControls: $("insureControls"),
    steps: $("steps"),
    summary: $("summary"),
    matrixBody: $("matrixBody"),
  };

  function money(n) {
    if (!Number.isFinite(n)) return "—";
    const rounded = Math.round(n * 100) / 100;
    return rounded.toLocaleString("ko-KR", {
      maximumFractionDigits: 2,
    });
  }

  function mode() {
    const checked = document.querySelector('input[name="mode"]:checked');
    return checked ? checked.value : "lock";
  }

  function read() {
    return {
      payout: Number(els.payout.value) || 0,
      ticketCost: Number(els.ticketCost.value) || 0,
      aName: els.gameAName.value.trim() || "1경기",
      bName: els.gameBName.value.trim() || "2경기",
      oddsA: Number(els.oddsA.value) || 0,
      oddsB: Number(els.oddsB.value) || 0,
      floor: Number(els.floorAmount.value) || 0,
      insure: Number(els.insureAmount.value) || 0,
      mode: mode(),
    };
  }

  function hedgeStakeForEqual(payout, odds) {
    if (odds <= 1) return 0;
    return payout / odds;
  }

  function hedgeStakeForFloor(payout, odds, floor) {
    if (odds <= 1) return 0;
    // If B loses: hedge return = stake * odds. Want that >= floor.
    // If B wins: net from ticket side after hedge cost = payout - stake.
    // Floor mode: stake = floor / odds (protect minimum when ticket dies).
    const cappedFloor = Math.min(Math.max(floor, 0), payout);
    return cappedFloor / odds;
  }

  function compute(state) {
    const { payout, oddsA, oddsB, floor, insure, mode: m } = state;

    let insureStake = 0;
    let bStakeIfAWins = 0;
    let steps = [];
    let summary = "";

    if (m === "lock") {
      bStakeIfAWins = hedgeStakeForEqual(payout, oddsB);
      const locked = payout - bStakeIfAWins;
      steps = [
        `${state.aName} 결과까지 대기합니다. (아직 헤지 안 함)`,
        `${state.aName}이 <strong>실패</strong>하면 원 티켓은 0. 추가 손실 없이 종료.`,
        `${state.aName}이 <strong>적중</strong>하면 ${state.bName} 반대에 <code>${money(bStakeIfAWins)}</code>을 겁니다.`,
        `뒷경기 어느 쪽이든 회수 ≈ <code>${money(locked)}</code> (당첨금 ${money(payout)} − 헤지 ${money(bStakeIfAWins)}).`,
      ];
      summary = `앞경기만 살리면 뒷경기에서 <span class="num">${money(locked)}</span>을 확정할 수 있습니다. 앞경기가 깨지면 회수는 0이라, 둘 다 틀림 대비는 ‘사전 보험’ 모드를 쓰세요.`;
    } else if (m === "floor") {
      bStakeIfAWins = hedgeStakeForFloor(payout, oddsB, floor);
      const ifBWins = payout - bStakeIfAWins;
      const ifBLoses = bStakeIfAWins * oddsB;
      steps = [
        `${state.aName} 결과까지 대기합니다.`,
        `${state.aName} 실패 시 원 티켓 0으로 종료.`,
        `${state.aName} 적중 시 ${state.bName} 반대에 <code>${money(bStakeIfAWins)}</code> (바닥 ${money(floor)} 기준).`,
        `뒷경기 적중: 회수 <code>${money(ifBWins)}</code> / 뒷경기 실패: 회수 <code>${money(ifBLoses)}</code>.`,
      ];
      summary = `적중 쪽으로 더 열고, 실패 시에도 최소 <span class="num">${money(ifBLoses)}</span>은 남깁니다.`;
    } else {
      // insure: pre-bet against A so that if A fails, recover `insure`
      insureStake = oddsA > 1 ? insure / oddsA : 0;
      bStakeIfAWins = hedgeStakeForEqual(payout, oddsB);
      const lockedIfAWins = payout - bStakeIfAWins - insureStake;
      const recoverIfAFails = insureStake * oddsA;
      steps = [
        `경기 전: ${state.aName} <em>반대</em>에 보험 <code>${money(insureStake)}</code> (목표 회수 ${money(insure)}).`,
        `${state.aName} 실패 → 보험 회수 <code>${money(recoverIfAFails)}</code>. 원 티켓 0. (둘 다 틀림·앞만 틀림 모두 이 금액)`,
        `${state.aName} 적중 → 보험금 ${money(insureStake)}는 소멸. 이어서 ${state.bName} 반대에 <code>${money(bStakeIfAWins)}</code>.`,
        `앞 적중 후 완전 헤지 시 순회수 ≈ <code>${money(lockedIfAWins)}</code> (당첨 ${money(payout)} − 뒷헤지 − 앞보험).`,
      ];
      summary = `앞경기 실패(둘 다 틀림 포함)여도 <span class="num">${money(recoverIfAFails)}</span> 회수. 앞·뒤 모두 살리면 약 <span class="num">${money(lockedIfAWins)}</span> 확정.`;
    }

    // Scenario matrix: A hit/miss × B hit/miss
    // Ticket pays only when A hit && B hit.
    const scenarios = [
      {
        key: "TT",
        label: `둘 다 적중 (${state.aName}✓ ${state.bName}✓)`,
        aHit: true,
        bHit: true,
      },
      {
        key: "TF",
        label: `앞만 적중 (${state.aName}✓ ${state.bName}✗)`,
        aHit: true,
        bHit: false,
      },
      {
        key: "FT",
        label: `뒤만 적중 (${state.aName}✗ ${state.bName}✓)`,
        aHit: false,
        bHit: true,
      },
      {
        key: "FF",
        label: `둘 다 실패 (${state.aName}✗ ${state.bName}✗)`,
        aHit: false,
        bHit: false,
      },
    ];

    const rows = scenarios.map((s) => {
      const ticketReturn = s.aHit && s.bHit ? payout : 0;
      let hedgeReturn = 0;
      let hedgeCost = 0;

      if (m === "insure") {
        hedgeCost += insureStake;
        if (!s.aHit) {
          hedgeReturn += insureStake * oddsA;
          // A failed → never place B hedge
        } else {
          hedgeCost += bStakeIfAWins;
          if (!s.bHit) hedgeReturn += bStakeIfAWins * oddsB;
        }
      } else {
        // sequential only: B hedge placed only if A hits
        if (s.aHit) {
          hedgeCost += bStakeIfAWins;
          if (!s.bHit) hedgeReturn += bStakeIfAWins * oddsB;
        }
      }

      const totalReturn = ticketReturn + hedgeReturn;
      const net = totalReturn - state.ticketCost - hedgeCost;

      return {
        ...s,
        ticketReturn,
        hedgeReturn,
        hedgeCost,
        totalReturn,
        net,
      };
    });

    return { steps, summary, rows, insureStake, bStakeIfAWins };
  }

  function render() {
    const state = read();
    const m = state.mode;
    els.floorControls.classList.toggle("hidden", m !== "floor");
    els.insureControls.classList.toggle("hidden", m !== "insure");

    if (state.oddsA <= 1 || state.oddsB <= 1 || state.payout <= 0) {
      els.steps.innerHTML = "<li>당첨금과 반대배당(1.01 이상)을 입력하세요.</li>";
      els.summary.textContent = "";
      els.matrixBody.innerHTML = "";
      return;
    }

    const result = compute(state);
    els.steps.innerHTML = result.steps.map((s) => `<li>${s}</li>`).join("");
    els.summary.innerHTML = result.summary;

    els.matrixBody.innerHTML = result.rows
      .map((r) => {
        const netClass = r.net > 0 ? "pos" : r.net < 0 ? "neg" : "zero";
        const totalClass = r.totalReturn > 0 ? "pos" : "zero";
        return `<tr>
          <td>${r.label}</td>
          <td class="mono">${money(r.ticketReturn)}</td>
          <td class="mono">${money(r.hedgeReturn)} <span style="color:var(--muted);font-weight:500">/투자 ${money(r.hedgeCost)}</span></td>
          <td class="mono ${totalClass}">${money(r.totalReturn)}</td>
          <td class="mono ${netClass}">${money(r.net)}</td>
        </tr>`;
      })
      .join("");
  }

  [
    els.payout,
    els.ticketCost,
    els.gameAName,
    els.gameBName,
    els.oddsA,
    els.oddsB,
    els.floorAmount,
    els.insureAmount,
  ].forEach((el) => el.addEventListener("input", render));

  document.querySelectorAll('input[name="mode"]').forEach((el) => {
    el.addEventListener("change", render);
  });

  render();
})();
