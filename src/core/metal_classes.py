from abc import ABC,abstractmethod
'''
this part for subscribe future between Gold,Palladium&platin

'''

class PreciousMetal(ABC):
    ''' base class for expesive metal '''
    def __init__(self,weight,purity,density,length,width,thickness,surface_defects):
        
        self.weight = weight 
        #kg
        self.purity = purity
        #0-1
        self.density = density
        #g/cm^3
        self.length = length
        self.width = width
        self.thickness = thickness
        #mm
        self.surface_defects = surface_defects
        #number of surface defects
        
    @abstractmethod
    def get_metal_type(self):
        pass
    
    def to_feature_list(self):
        return [self.weight, self.purity, self.density, self.length,
                self.width, self.thickness, self.surface_defects]
        
class Gold(PreciousMetal):

    def get_metal_type(self):
        return 'Gold'

class Platinum(PreciousMetal):
    def get_metal_type(self):
        return "Platinum"

class Palladium(PreciousMetal):
    
    def get_metal_type(self):
        return 'Palladium'
    
    
