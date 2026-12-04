from pathlib import Path
import hashlib,json
from evaluation import server
Base=server.TrainingNormalizer
class Variant(Base):
 def __init__(self,root,benchmark,checkpoint):
  super().__init__(root,benchmark,checkpoint)
  if benchmark=='robocasa50':
   d=Path(__file__).parent;m=json.loads((d/'perturbation.json').read_text());assert self.sha256==m['original']['sha256'];self.path=d/'actionnorm_0p85pct.json';raw=self.path.read_bytes();self.sha256=hashlib.sha256(raw).hexdigest();assert self.sha256==m['variant_sha256'];self.stats=json.loads(raw);print('ACTIVE_RC50_VARIANT',self.sha256,flush=True)
server.TrainingNormalizer=Variant
server.main()
