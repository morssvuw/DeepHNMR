


import torch
Module=torch.nn.Module#less typing define stuff  
L=torch.nn.Linear
LN=torch.nn.LayerNorm 
A=torch.nn.LeakyReLU 
S=torch.nn.Sequential   

class Stage(Module):
    """
    proposed summation layer
    """
    def __init__(self,dim=100):
        super(Stage, self).__init__() 
        self.dim=dim
        self.g=S(LN(dim),L(dim,dim*2),A())
        self.a=S(LN(dim),L(dim,dim*2),A())
        self.c=S(LN(dim*2),L(dim*2,dim),A(),L(dim,dim))  
    def forward(self,x):
        shp=x.shape#b by n by d 
        dim=self.dim 
        up=self.c(self.g(x).sum(1,keepdim=True)+self.a(x ))
        return (up+x)


      
class Member(Module):
    """ 
    ensemble DFT member
    """
    def __init__(self,dim=50, lyrs=2,maxpos=100,bands=10):
        super(Member, self).__init__()#MDLTYP='SUMM'##SUMM  or TRANS
        self.layers=S(*[Stage(dim) for i in range(lyrs)]) 
        self.atomEnc=torch.nn.Embedding(256,dim )#encodes atoms  
        self.distNet=S(*[S(L(bands*2,dim))  ])    
        self.atomNet=S(L(dim,dim*2),A(),L(dim*2,dim)) 
        self.dim=dim 
        self.lyrs=lyrs
        self.maxpos=maxpos
        self.bands=bands
        self.read=S(*[S(L(dim,dim//2),A(),L(dim//2,2))   ]) 
        self.currentInp=0 
        self.currentOut=0 
        self.distNet3=S(*[S(L(bands*2,dim))  ]) ###for neibouhts  
        self.nslvl=0  #DURING TESTING WE DONT USE NOISE,SET ACCORDINGLY IN TRAINING
    def noisex(self,x): return x+torch.randn(x.shape,device=x.device)* self.nslvl
    def sine(self,x,mx):#x is b seq 1
        """Sin embedding mx is expected max range"""
        freqs=self.noisex(x).div(mx).sub(.5).mul(2**torch.arange(self.bands,device=x.device).view(1,1,-1))
        return torch.cat([freqs.sin(),freqs.cos()],dim=-1)  
    def encodeDist(self,dist): 
        return self.distNet[self.currentInp](self.sine(dist,self.maxpos))   
    def encodeDistPair(self,dist): 
        return self.distNet3[self.currentInp](self.sine(dist,5))    
    def processMol(self,D  ):
        """process atoms in mol   using own subnetworks"""   
        A1 =  [  self.atomEnc(i[0].long().view(-1)).view(1,-1,self.dim) + self.encodeDist(i[2].view(i[2].shape[0],-1,1))    for i in D]  #atom1 embed + atom1ToTargetH
        A2 =  [  self.atomEnc(i[1].long().view(-1)).view(1,-1,self.dim) + self.encodeDist(i[3].view(i[3].shape[0],-1,1))    for i in D]  #atom2 embed + atom2ToTargetH
        pd =  [  self.encodeDistPair( i[4].view(1,-1,1) )      for i in D] #pair wise
        AE = [ self.atomNet(A1[i]+A2[i]+pd[i]).sum(1,keepdim=True) for i in range(len(pd))]  #encode each atom
        AE = torch.cat( AE,dim=1) 
        return AE
    def forward(self, D ):  
        lastact=self.layers(  self.processMol(D) )  
        return self.read[self.currentOut]( lastact)




class  Ensemb(Module):
    """ Implements ensemble
    """
    def __init__(self,dim=64, lyrs=2,maxpos=100,bands=10, num=16):
        super(Ensemb, self).__init__()
        self.nets=torch.nn.ModuleList( [   Member(dim=dim, lyrs=lyrs ,maxpos=maxpos,bands=bands)           for i in range(num)                   ]       )
        self.num=num  
    def forward(self,D,whch ): 
        outs=[] 
        for i in whch: 
            outs.append(  self.nets[i](D).unsqueeze(0)  )
        return torch.cat( outs)




