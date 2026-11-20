// Pure teaching functions. These do not execute or emulate neural-network training.
(function(root) {
  const clip = (x, limit) => Math.max(-limit, Math.min(limit, x));
  function loss(x) { return x ** 4 / 4 + x * x / 2; }
  function measurement(x, sigma) {
    return {exactDescent: -(x ** 3 + x), probeDescent: (loss(x-sigma)-loss(x+sigma))/(2*sigma)};
  }
  function filters(evidence, rho, nu) {
    let C=0, S=0, rawS=0;
    return evidence.map((M,t) => {
      C=rho*C+(1-rho)*M;
      S=nu*S+(1-nu)*C*C;
      rawS=nu*rawS+(1-nu)*M*M;
      return {t,M,C,S,rawS,P:clip(C/(Math.sqrt(S)+1e-8),.08)};
    });
  }
  function observe(A, target, angle) {
    const u=[Math.cos(angle),Math.sin(angle)];
    const measured=u[0]*target[0]+u[1]*target[1];
    const predicted=u[0]*A[0]+u[1]*A[1];
    return {before:A.slice(),after:A.map((a,i)=>a+u[i]*(measured-predicted)),measured,predicted};
  }
  function stateCost(W,H,r,q) {
    const dims=[[W,3072],...Array.from({length:H-1},()=>[W,W]),[q,W]];
    const P=dims.reduce((a,[out,input])=>a+out*input+out,0);
    const fsValues=dims.reduce((a,[out,input])=>{const k=Math.min(r,out,input);return a+(out+input)*k+2*k*k;},0);
    return {parameters:P,adamBytes:4*2*P,hfdPriorBytes:4*H*W*q,
      hfdHadamardBytes:4*W*W,fsBytes:4*fsValues,probeCalls:1+2*4*(H+1),suffixTraversals:H*(H-1)/2};
  }
  root.HFDDemo={loss,measurement,filters,observe,stateCost};
})(globalThis);
