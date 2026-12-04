"""Offline model-download regression tests; no model weights are fetched."""
import copy,hashlib,importlib.util,json,os,subprocess,sys,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('model_downloads',ROOT/'scripts/download_models.py')
dm=importlib.util.module_from_spec(spec);spec.loader.exec_module(dm)
def entry(path,data):return dict(path=path,size=len(data),sha256=hashlib.sha256(data).hexdigest())
def fixture():
    content={'base':{'model.safetensors':b'base payload'},'generalist':{'model.safetensors':b'generalist payload'},'text_encoder':{'config.json':b'{}','shard.safetensors':b'encoder weights'},'vae':{'vae.pth':b'vae weights'}}
    folders={'base':'Base','generalist':'Generalist','text_encoder':'Qwen','vae':'VAE'}
    resources={n:dict(repo_id='owner/'+n,revision=None if n=='generalist' else 'a'*40,directory=folders[n],files=[entry(p,b) for p,b in files.items()]) for n,files in content.items()}
    return dict(schema_version=1,profiles={'base':['base','text_encoder','vae'],'generalist':['generalist','text_encoder','vae'],'auxiliary':['text_encoder','vae']},resources=resources),content
class FakeHub:
    def __init__(self,content):self.content=content;self.downloads=[];self.resolved=[]
    def resolve(self,resource):self.resolved.append(resource['repo_id']);return 'b'*40
    def download(self,resource,revision,item,destination):
        name=resource['repo_id'].split('/')[-1];self.downloads.append((name,revision,item['path']))
        p=destination/item['path'];p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(self.content[name][item['path']])
class ModelDownloads(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix="model test's ");self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)/'models';self.lock,self.content=fixture();self.hub=FakeHub(self.content)
    def prepare(self,profile,overrides=None,verify=False):
        with (dm.nullcontext() if verify else dm.download_lock(self.root)):
            return dm.prepare_resources(self.lock,profile,self.root,overrides or {},self.hub,verify)
    def test_generalist_lock_matches_current_runtime_release(self):
        lock=json.loads((ROOT/'scripts/models.lock.json').read_text())
        ref=json.loads((ROOT/'tools/closed_loop_benchmarks/checkpoints/Generalist/reference.json').read_text())
        item=lock['resources']['generalist']['files'][0]
        self.assertEqual((item['size'],item['sha256']),(ref['hub']['checkpoint_bytes'],ref['hub']['sha256']))
    def source_file(self,data=b'verified source'):
        p=self.root/'source';p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data);return p,dm.identity(p)
    def test_failed_generalist_install_does_not_publish_completion(self):
        destination=self.root/'runtime/model.safetensors';source,ident=self.source_file()
        with patch.object(dm.subprocess,'run',side_effect=subprocess.CalledProcessError(1,['installer'])):
            with self.assertRaises(subprocess.CalledProcessError):dm.install_generalist(source,destination,ident)
        self.assertFalse((destination.parent/'Generalist/.complete').exists())
    def test_failed_generalist_semantics_does_not_publish_completion(self):
        destination=self.root/'runtime/model.safetensors';source,ident=self.source_file()
        with patch.object(dm.subprocess,'run',side_effect=[None,subprocess.CalledProcessError(1,['semantics'])]):
            with self.assertRaises(subprocess.CalledProcessError):dm.install_generalist(source,destination,ident)
        self.assertFalse((destination.parent/'Generalist/.complete').exists())
    def test_source_changed_after_verification_is_not_installed(self):
        destination=self.root/'runtime/model.safetensors';source,ident=self.source_file()
        os.utime(source,ns=(ident['mtime_ns']+10**9,ident['mtime_ns']+10**9))
        with patch.object(dm.subprocess,'run',side_effect=AssertionError('installer must not run')):
            with self.assertRaisesRegex(ValueError,'changed after its SHA256 verification'):dm.install_generalist(source,destination,ident)
        self.assertFalse((destination.parent/'Generalist/.complete').exists())
    def test_reused_installation_rewritten_during_install_gets_no_marker(self):
        source,ident=self.source_file();calls=[]
        def run(*a,**kw):
            calls.append(a)
            if len(calls)==2:source.write_bytes(b'rewritten payloa')  # external writer, same size
        with patch.object(dm.subprocess,'run',side_effect=run):
            with self.assertRaisesRegex(ValueError,'before the completion marker'):dm.install_generalist(source,source,ident)
        self.assertFalse((self.root/'Generalist/.complete').exists())
        source,ident=self.source_file()
        with patch.object(dm.subprocess,'run',return_value=None):dm.install_generalist(source,source,ident)
        self.assertEqual((self.root/'Generalist/.complete').read_text(),'Generalist\n')
    def test_hardlinked_reuse_replaced_during_install_gets_no_marker(self):
        source,_=self.source_file();dest=self.root/'eval/model.safetensors';dest.parent.mkdir();os.link(source,dest);ident=dm.identity(source);calls=[]  # link first: it updates ctime
        def run(*a,**kw):
            calls.append(a)
            if len(calls)==1:tmp=dest.with_name('.swap');tmp.write_bytes(b'rewritten payloa');os.replace(tmp,dest)
        with patch.object(dm.subprocess,'run',side_effect=run):
            with self.assertRaisesRegex(ValueError,'before the completion marker'):dm.install_generalist(source,dest,ident)
        self.assertFalse((dest.parent/'Generalist/.complete').exists())
    def test_symlink_destination_replaced_by_installed_copy_is_not_reuse(self):
        source,ident=self.source_file();dest=self.root/'eval/model.safetensors';dest.parent.mkdir();dest.symlink_to(source)
        def run(args,**kw):
            if 'install_eval_weight.py' in str(args[1]):tmp=dest.with_name('.install');tmp.write_bytes(source.read_bytes());os.replace(tmp,dest)
        with patch.object(dm.subprocess,'run',side_effect=run):dm.install_generalist(dest,dest,ident)
        self.assertFalse(dest.is_symlink());self.assertEqual((dest.parent/'Generalist/.complete').read_text(),'Generalist\n')
    def test_missing_file_not_downloaded_through_resource_directory_ancestor_link(self):
        self.lock['resources']['generalist']['directory']='group/Generalist';dm.validate_lock(self.lock)
        self.root.mkdir();shared=Path(self.tmp.name)/'shared';shared.mkdir();(self.root/'group').symlink_to(shared,target_is_directory=True)
        with self.assertRaisesRegex(ValueError,'Incomplete symlinked'):self.prepare('generalist')
        self.assertEqual(list(shared.iterdir()),[])
    def test_linked_root_itself_is_allowed(self):
        real=Path(self.tmp.name)/'real models';real.mkdir();self.root.symlink_to(real,target_is_directory=True)
        paths,_=self.prepare('base');self.assertTrue((real/'Base/model.safetensors').is_file())
    def test_missing_file_not_downloaded_through_nested_symlink(self):
        self.lock['resources']['generalist']['files'][0]['path']='release/model.safetensors';self.content['generalist']={'release/model.safetensors':b'generalist payload'}
        dest=self.root/'Generalist';dest.mkdir(parents=True);shared=Path(self.tmp.name)/'shared';shared.mkdir();(dest/'release').symlink_to(shared,target_is_directory=True)
        dm.validate_lock(self.lock)
        with self.assertRaisesRegex(ValueError,'Incomplete symlinked'):self.prepare('generalist')
        self.assertEqual(list(shared.iterdir()),[]);self.assertFalse(any(x[0]=='generalist' for x in self.hub.downloads))
    def test_base_excludes_generalist(self):
        paths,_=self.prepare('base');self.assertEqual(set(paths),{'base','text_encoder','vae'});self.assertFalse(any(x[0]=='generalist' for x in self.hub.downloads))
    def test_auxiliary_excludes_both_primary_models(self):
        paths,_=self.prepare('auxiliary');self.assertEqual(set(paths),{'text_encoder','vae'})
    def test_auxiliaries_reused_across_profiles(self):
        self.prepare('base');count=len(self.hub.downloads);_,r=self.prepare('generalist')
        self.assertEqual(len(self.hub.downloads),count+1);self.assertEqual(self.hub.resolved,['owner/generalist'])
        self.assertTrue(all(x['verification']=='full_sha256' for x in r['resources']['text_encoder']['files']))
    def test_config_alone_does_not_skip_missing_shards(self):
        p=self.root/'Qwen/config.json';p.parent.mkdir(parents=True);p.write_bytes(b'{}');self.prepare('auxiliary')
        self.assertIn(('text_encoder','a'*40,'shard.safetensors'),self.hub.downloads)
    def test_corruption_invalidates_cache_without_overwrite(self):
        self.prepare('base');p=self.root/'Base/model.safetensors';bad=b'x'*p.stat().st_size;p.write_bytes(bad);count=len(self.hub.downloads)
        with self.assertRaisesRegex(ValueError,'SHA256 mismatch'):self.prepare('base')
        self.assertEqual(p.read_bytes(),bad);self.assertEqual(len(self.hub.downloads),count)
    def test_local_primary_is_verified_then_symlinked(self):
        self.prepare('auxiliary');p=Path(self.tmp.name)/'local weight';p.write_bytes(self.content['generalist']['model.safetensors']);before=dm.identity(p)
        paths,r=self.prepare('generalist',{'generalist':p});self.assertTrue(paths['generalist'].is_symlink());self.assertEqual(paths['generalist'].resolve(),p.resolve());self.assertEqual(before,dm.identity(p));self.assertIsNone(r['resources']['generalist']['resolved_revision'])
    def test_local_runtime_install_does_not_replace_hub_cache(self):
        self.prepare('generalist')
        source=self.root/'installed/model.safetensors';source.parent.mkdir();source.write_bytes(b'local native')
        lock=copy.deepcopy(self.lock);lock['resources']['generalist']['files']=[entry('model.safetensors',b'local native')]
        paths,_=dm.prepare_resources(lock,'generalist',self.root,{'generalist':source},self.hub,link_generalist=False)
        self.assertEqual(paths['generalist'],source)
        self.assertEqual((self.root/'Generalist/model.safetensors').read_bytes(),self.content['generalist']['model.safetensors'])
    def test_wrong_local_weight_does_not_publish(self):
        p=Path(self.tmp.name)/'bad';p.write_bytes(b'bad')
        with self.assertRaisesRegex(ValueError,'Size mismatch'):self.prepare('generalist',{'generalist':p})
        self.assertFalse((self.root/'Generalist/model.safetensors').exists())
    def test_incomplete_local_encoder_remains_read_only(self):
        p=Path(self.tmp.name)/'local encoder';p.mkdir();(p/'config.json').write_bytes(b'{}')
        with self.assertRaises(FileNotFoundError):self.prepare('auxiliary',{'text_encoder':p})
        self.assertFalse((p/'shard.safetensors').exists());self.assertEqual(self.hub.downloads,[])
    def test_missing_shard_in_symlinked_directory_is_not_downloaded(self):
        p=Path(self.tmp.name)/'local encoder';p.mkdir();(p/'config.json').write_bytes(b'{}');self.root.mkdir();(self.root/'Qwen').symlink_to(p,target_is_directory=True)
        with self.assertRaisesRegex(ValueError,'Incomplete symlinked'):self.prepare('auxiliary')
        self.assertFalse((p/'shard.safetensors').exists());self.assertEqual(self.hub.downloads,[])
    def test_broken_symlink_not_replaced(self):
        p=self.root/'Base/model.safetensors';p.parent.mkdir(parents=True);p.symlink_to('/missing/kairos-weight')
        with self.assertRaises(FileNotFoundError):self.prepare('base')
        self.assertTrue(p.is_symlink());self.assertEqual(self.hub.downloads,[])
    def test_verify_only_full_offline_without_writes(self):
        self.prepare('base');before=sorted(str(x) for x in self.root.rglob('*'));count=len(self.hub.downloads)
        _,r=self.prepare('base',verify=True)
        self.assertEqual(before,sorted(str(x) for x in self.root.rglob('*')));self.assertEqual(count,len(self.hub.downloads));self.assertTrue(all(x['verification']=='full_sha256' for v in r['resources'].values() for x in v['files']))
        self.assertFalse((self.root/'.verified-model-files.json').exists())
    def test_optional_metadata_may_be_absent_locally_but_is_fetched_online(self):
        self.lock['resources']['text_encoder']['files'].append(dict(entry('README.md',b'readme'),optional=True));self.content['text_encoder']['README.md']=b'readme'
        p=Path(self.tmp.name)/'runtime encoder';p.mkdir();(p/'config.json').write_bytes(b'{}');(p/'shard.safetensors').write_bytes(b'encoder weights')
        _,r=self.prepare('auxiliary',{'text_encoder':p})
        self.assertEqual({x['path']:x['verification'] for x in r['resources']['text_encoder']['files']}['README.md'],'absent_optional');self.assertFalse(any(x[0]=='text_encoder' for x in self.hub.downloads))
        _,r=self.prepare('auxiliary',{'text_encoder':p},verify=True)
        other=Path(self.tmp.name)/'online';self.root=other;self.prepare('auxiliary')
        self.assertIn(('text_encoder','a'*40,'README.md'),self.hub.downloads);self.assertEqual((other/'Qwen/README.md').read_bytes(),b'readme')
    def test_optional_metadata_is_verified_when_present(self):
        self.lock['resources']['text_encoder']['files'].append(dict(entry('README.md',b'readme'),optional=True))
        p=Path(self.tmp.name)/'runtime encoder';p.mkdir();(p/'config.json').write_bytes(b'{}');(p/'shard.safetensors').write_bytes(b'encoder weights');(p/'README.md').write_bytes(b'tampered')
        with self.assertRaisesRegex(ValueError,'Size mismatch|SHA256 mismatch'):self.prepare('auxiliary',{'text_encoder':p})
    def test_all_optional_resource_rejected(self):
        lock=copy.deepcopy(self.lock)
        for f in lock['resources']['vae']['files']:f['optional']=True
        with self.assertRaisesRegex(ValueError,'required'):dm.validate_lock(lock)
    def test_rejected_download_is_removed_but_user_file_is_kept(self):
        self.content['vae']['vae.pth']=b'vae weightz'
        with self.assertRaisesRegex(ValueError,'SHA256 mismatch'):self.prepare('auxiliary')
        self.assertFalse((self.root/'VAE/vae.pth').exists())
    def test_runtime_lock_requires_exactly_the_evaluator_qwen_files(self):
        lock=json.loads((ROOT/'scripts/models.lock.json').read_text())
        aux=json.loads((ROOT/'tools/closed_loop_benchmarks/checkpoints/Generalist/auxiliary_assets.json').read_text())
        required={f['path']:(f['size'],f['sha256']) for f in lock['resources']['text_encoder']['files'] if not f.get('optional')}
        self.assertEqual(required,{k:(v['bytes'],v['sha256']) for k,v in aux['text_encoder'].items()})
        vae=lock['resources']['vae']['files'][0];self.assertEqual((vae['size'],vae['sha256']),(aux['vae']['bytes'],aux['vae']['sha256']))
    def test_installed_generalist_is_reused_offline(self):
        repo=Path(self.tmp.name)/'repo';lock_path=Path(self.tmp.name)/'lock.json';lock_path.write_text(json.dumps(self.lock))
        evaldir=Path(self.tmp.name)/'eval';evaldir.mkdir();installed=evaldir/'model.safetensors';installed.write_bytes(b'installed runtime')
        encoder=Path(self.tmp.name)/'enc';encoder.mkdir();[(encoder/k).write_bytes(v) for k,v in self.content['text_encoder'].items()]
        vae=Path(self.tmp.name)/'vae.pth';vae.write_bytes(self.content['vae']['vae.pth'])
        def identity(lock,source):lock['resources']['generalist']['files'][0].update(size=source.stat().st_size,sha256=hashlib.sha256(source.read_bytes()).hexdigest())
        installs=[]
        class NoHub:
            def __init__(self,*a):pass
            def resolve(self,r):raise AssertionError('Hub must not be used')
            download=resolve
        with patch.object(dm,'REPO',repo),patch.object(dm,'Hub',NoHub),patch.object(dm,'generalist_local_identity',identity),\
             patch.object(dm,'install_generalist',lambda s,d,i:installs.append((s,d,i==dm.identity(s))) or d),patch.dict(os.environ,{},clear=False):
            for k in ['KAIROS_GENERALIST','KAIROS_CHECKPOINT']:os.environ.pop(k,None)
            dm.main(['--model','generalist','--root',str(self.root),'--manifest',str(lock_path),'--eval-weights-dir',str(evaldir),'--text-encoder-dir',str(encoder),'--vae-file',str(vae)])
        self.assertEqual(installs,[(installed,installed,True)]);self.assertFalse((self.root/'Generalist').exists())
        receipt=json.loads((self.root/'generalist.receipt.json').read_text());self.assertTrue(receipt['reused_installed_checkpoint'])
        self.assertIn(dm.shlex.quote(str(installed)),(repo/'tools/closed_loop_benchmarks/env/models.env').read_text())
    def test_installer_trusts_caller_verified_installed_file_without_rehash(self):
        spec=importlib.util.spec_from_file_location('iew',ROOT/'scripts/install_eval_weight.py');iew=importlib.util.module_from_spec(spec);spec.loader.exec_module(iew)
        ref=json.loads((ROOT/'tools/closed_loop_benchmarks/checkpoints/Generalist/reference.json').read_text())
        d=Path(self.tmp.name)/'eval';d.mkdir();p=d/'model.safetensors';p.write_bytes(b'not hashed again')
        with patch.object(iew,'transfer',side_effect=AssertionError('re-hashed')):iew.install(p,p,ref,source_verified=True)
        with self.assertRaises(ValueError):iew.install(p,p,ref)
    def test_revision_receipt_retained_on_reuse(self):
        _,r=self.prepare('generalist');(self.root/'generalist.receipt.json').write_text(json.dumps(r));_,r=self.prepare('generalist')
        self.assertEqual(r['resources']['generalist']['resolved_revision'],'b'*40);self.assertEqual(len(self.hub.resolved),1)
    def test_activation_handles_spaces_and_clears_opposite_model(self):
        paths,_=self.prepare('base');p=self.root/'base.env';p.write_text(dm.environment_text('base',paths))
        r=subprocess.run(['bash','-c','KAIROS_CHECKPOINT=stale; source "$1"; printf "%s\\n" "$KAIROS_PRETRAINED" "${KAIROS_CHECKPOINT-unset}"','test',str(p)],capture_output=True,text=True,check=True)
        self.assertEqual(r.stdout.splitlines(),[str(paths['base']),'unset'])
    def test_resolve_checks_remote_sha_and_size(self):
        item=self.lock['resources']['generalist']['files'][0]
        info=types.SimpleNamespace(sha='b'*40,siblings=[types.SimpleNamespace(rfilename=item['path'],lfs=types.SimpleNamespace(sha256=item['sha256'],size=item['size']))])
        module=types.ModuleType('huggingface_hub');module.HfApi=lambda:types.SimpleNamespace(model_info=lambda *a,**kw:info)
        with patch.dict(sys.modules,{'huggingface_hub':module}):
            self.assertEqual(dm.Hub(True).resolve(self.lock['resources']['generalist']),'b'*40)
            info.siblings[0].lfs.sha256='0'*64
            with self.assertRaisesRegex(ValueError,'differs from the locked'):dm.Hub().resolve(self.lock['resources']['generalist'])
    def test_hub_auth_error_gives_local_file_alternative(self):
        def fail(*a,**kw):raise PermissionError('private')
        module=types.ModuleType('huggingface_hub');module.HfApi=lambda:types.SimpleNamespace(model_info=fail)
        with patch.dict(sys.modules,{'huggingface_hub':module}):
            with self.assertRaisesRegex(RuntimeError,'--generalist-file'):dm.Hub().resolve(self.lock['resources']['generalist'])
    def test_download_uses_immutable_revision_and_explicit_anonymous(self):
        calls=[];module=types.ModuleType('huggingface_hub');module.hf_hub_download=lambda **kw:calls.append(kw)
        with patch.dict(sys.modules,{'huggingface_hub':module}):dm.Hub(True).download(self.lock['resources']['base'],'a'*40,self.lock['resources']['base']['files'][0],self.root)
        self.assertEqual(calls[0]['revision'],'a'*40);self.assertIs(calls[0]['token'],False)
    def test_mutable_revision_and_escape_paths_rejected(self):
        for field,value in [('directory','../outside'),('revision','main')]:
            lock=copy.deepcopy(self.lock);lock['resources']['base'][field]=value
            with self.assertRaises(ValueError):dm.validate_lock(lock)
    def test_plan_has_no_writes_or_downloads(self):
        p=Path(self.tmp.name)/'lock.json';p.write_text(json.dumps(self.lock))
        r=subprocess.run([sys.executable,str(ROOT/'scripts/download_models.py'),'--model','base','--root',str(self.root),'--manifest',str(p),'--plan'],capture_output=True,text=True)
        self.assertEqual(r.returncode,0,r.stderr);self.assertFalse(self.root.exists());self.assertEqual(set(json.loads(r.stdout)['resources']),{'base','text_encoder','vae'})
if __name__=='__main__':unittest.main()
